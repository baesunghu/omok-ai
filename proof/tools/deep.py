"""Proves hard positions with two helpers: a strong engine that says where to look, and the prover that says what is true.

    python tools/deep.py state/f6-e5 --batch build/batch11 --net net/threat.net --guide net/guide11.net \
        --engine <folder with pbrain-rapfi> --known "books/11x11/*.book books/11x11/open/*.book" --hours 2 f6 e5

A tree of positions is kept in memory. Black, the attacker, is to move in a "choice" node: one good move is enough. An
"all" node is the position after such a move: every reply of White has to lose. To expand an "all" node the prover tries
all replies for a second each; most of them fall at once. For each reply that is left the engine names Black's best
moves and how good they look. That gives a guess of the work ahead, in seconds: for a choice the cheapest move, for an
"all" node the sum of its open replies. The program always goes on with the cheapest way to finish the whole proof, and
there with the hardest reply (one of the workers takes the easiest, to collect what is almost done). Work already done counts as a lower bound of the work ahead, so a line that keeps
resisting becomes less attractive than its alternatives.

This is job-level proof-number search (Wu et al., "Job-Level Proof-Number Search for Connect6", 2010) with the prover
and the engine as the jobs. The engine is only a compass: every win comes from the prover, all of them are collected in
<state>.book, and at the end prove --known <state>.book --cert ... and check decide.
The state is saved every two minutes; the same command goes on where it stopped.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, tempfile, threading, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("state"); ap.add_argument("moves", nargs="+"); ap.add_argument("--batch", required=True); ap.add_argument("--net", required=True)
ap.add_argument("--guide", required=True); ap.add_argument("--engine", required=True); ap.add_argument("--known", default="")
ap.add_argument("--size", type=int, default=11); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--hours", type=float, default=1)
ap.add_argument("--also", default="", help="moves of Black to try in the first position besides those of the engine")
ap.add_argument("--quick", type=float, default=0.8, help="seconds of the prover for each reply"); ap.add_argument("--long", type=float, default=6, help="seconds for a position that is looked at closely")
a = ap.parse_args()
N, NC, B = a.size, a.size ** 2, (a.size ** 2 + 7) // 8
cell = lambda s: (int(s[1:]) - 1) * N + ord(s[0]) - 97
name = lambda c: chr(97 + c % N) + str(c // N + 1)
SYM = []
for k in range(8):
    m = []
    for c in range(NC):
        r, q = divmod(c, N)
        r, q = (N - 1 - r if k & 1 else r), (N - 1 - q if k & 2 else q)
        m.append(q * N + r if k & 4 else r * N + q)
    SYM.append(m)
EXE = ".exe" if os.name == "nt" else ""


def key(moves):                                   # the position as the books write it, and the symmetry that leads there
    best = None
    for k, m in enumerate(SYM):
        w = [0, 0]
        for i, c in enumerate(moves): w[i & 1] |= 1 << m[c]
        s = w[0].to_bytes(B, "little") + w[1].to_bytes(B, "little")
        if best is None or s < best[0]: best = (s, k)
    return best


# ---------- books ----------
pool, lock = {}, threading.RLock()                # everything proven so far: position -> Black's move
def read_book(file):
    head, body = open(file, "rb").read().split(b"\ndata\n", 1)
    return {body[i:i + 2 * B]: body[i + 2 * B:i + 2 * B + 1] for i in range(0, len(body), 2 * B + 1)}
def write_book(file):
    with lock: items = list(pool.items())
    with open(file + ".tmp", "wb") as o:
        o.write(f"gomoku-certificate 1\nsize {N}\nattacker black\nstart {' '.join(a.moves)}\nlines {len(items)}\ndata\n".encode())
        o.write(b"".join(k + m for k, m in items))
    os.replace(file + ".tmp", file)


# ---------- the two helpers ----------
def prover(moves, tries, seconds):                # tries each continuation; returns those that Black does not win yet
    tmp = tempfile.mktemp(prefix="deep", suffix=".book")
    cmd = [a.batch, "--net", a.net, "--guide", a.guide, "--seconds", str(seconds), "--known", a.state + ".book", "--book", tmp]
    out = subprocess.run(cmd + [name(c) for c in moves] + [":"] + [name(c) for c in tries], capture_output=True, text=True).stdout
    res = {cell(l.split()[0]): l.split()[1] == "won" for l in out.splitlines() if len(l.split()) == 5}
    assert len(res) == len(tries), out[-300:]
    with lock: pool.update((k, m) for k, m in read_book(tmp).items() if k not in pool)
    os.remove(tmp)
    return [c for c in tries if not res[c]]


class Engine:                                     # Rapfi, Gomocup protocol with multi-PV
    def __init__(self): self.p = None
    def send(self, s): self.p.stdin.write((s + "\n").encode()); self.p.stdin.flush()
    def line(self): 
        l = self.p.stdout.readline()
        if not l: raise OSError("the engine has stopped")
        return l.decode(errors="replace").strip()
    def start(self):
        self.p = subprocess.Popen([os.path.join(a.engine, "pbrain-rapfi" + EXE)], cwd=a.engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.send(f"START {N}")
        while self.line() != "OK": pass
        for c in ("rule 0", "thread_num 1", f"max_memory {512 << 20}", "timeout_match 1000000000"): self.send("INFO " + c)
    def ask(self, moves, seconds, best):          # -> [(move, score)]; a forced win in n moves scores 10000 - n
        for attempt in (1, 2):
            if self.p is None: self.start()
            guard = threading.Timer(3 * seconds + 20, self.p.kill); guard.start()
            try:
                self.send("ABOUT")
                while "name=" not in self.line(): pass
                self.send(f"INFO timeout_turn {int(seconds * 1000)}"); self.send("YXBOARD")
                for i, c in enumerate(moves): self.send(f"{c % N},{c // N},{1 if i % 2 == len(moves) % 2 else 2}")
                self.send("DONE"); self.send(f"YXNBEST {best}")
                found = {}
                while True:
                    l = self.line(); m = re.match(r"MESSAGE \((\d+)\) (\S+) \| \S+ \| (\w+)", l)
                    if m: found[int(m[1])] = (cell(m[3].lower()), score(m[2]))
                    m = re.match(r"MESSAGE Depth \S+ \| Eval (\S+) \|.*\| (\w+)", l)
                    if m: found[0] = (cell(m[2].lower()), score(m[1]))
                    m = re.match(r"^(\d+),(\d+)( \d+,\d+)*$", l)
                    if m: found = found or {0: (int(m[2]) * N + int(m[1]), 9999)}; break
                out = {}
                for c, v in found.values(): out[c] = max(v, out.get(c, -1e9))
                return sorted(out.items(), key=lambda x: -x[1])
            except (OSError, ValueError): self.p = None
            finally: guard.cancel()
        return []
def score(s):
    m = re.match(r"([+-])M(\d+)", s)
    if m: return 10000 - int(m[2]) if m[1] == "+" else int(m[2]) - 10000
    return float(s)


# ---------- the tree ----------
def guess(v):                                     # seconds of work that a score promises
    if v > 5000: return 1 + (10000 - v) / 5
    if v < -5000: return 1e9
    return 2 ** min(17, max(1, 13.5 - v / 75))

class Choice:                                     # Black to move
    def __init__(self, moves): self.moves = moves; self.won = False; self.spent = 0; self.asked = 0; self.ways = []; self.busy = False
class All:                                        # after Black's move: White to move
    def __init__(self, moves, value): self.moves = moves; self.value = value; self.spent = 0; self.open = None; self.busy = False

nodes = {}                                        # key -> Choice
def node(moves):
    k = key(moves)[0]
    if k not in nodes: nodes[k] = Choice(moves); nodes[k].won = k in pool
    return nodes[k]

def cost(x, memo):
    if id(x) in memo: return memo[id(x)]
    if isinstance(x, Choice): c = 0 if x.won else max(x.spent, min((cost(w, memo) for w in x.ways), default=60))
    else: c = guess(x.value) * (1 if x.value > 5000 else 4) if x.open is None else sum(cost(r, memo) for r in x.open if not r.won)
    if isinstance(x, All): c = max(c, x.spent)
    memo[id(x)] = c
    return c

def pick(x, memo, path, easy=False):              # the next job below x: (kind, node, path) or None if all are taken
    path = path + [x]
    if isinstance(x, Choice):
        if x.busy: return None
        if x.asked < (2 if x.spent < 400 else 3 if x.spent < 3000 else 4): return "look", x, path
        ways = sorted(x.ways, key=lambda w: cost(w, memo))
        for w in ways[:2]:
            if cost(w, memo) <= 4 * cost(ways[0], memo) and cost(w, memo) < 1e8:
                j = pick(w, memo, path, easy)
                if j: return j
        return None
    if x.busy: return None
    if x.open is None: return "expand", x, path
    for r in sorted((r for r in x.open if not r.won), key=lambda r: cost(r, memo) if easy else -cost(r, memo)):
        j = pick(r, memo, path, easy)
        if j: return j
    return None

def settle():                                     # carries wins upwards
    again = True
    while again:
        again = False
        for k, x in list(nodes.items()):
            if x.won: continue
            if k in pool: x.won = again = True; continue
            for w in x.ways:
                if w.open is not None and all(r.won for r in w.open):
                    x.won = again = True
                    pool[k] = bytes([SYM[key(x.moves)[1]][w.moves[-1]]])
                    break

def distinct(moves):                              # White's replies, one of each group of symmetric ones
    seen, out = set(), []
    for c in range(NC):
        if c in moves: continue
        k = key(moves + [c])[0]
        if k not in seen: seen.add(k); out.append(c)
    return out

ASK = [(1.5, 3), (8, 4), (40, 6), (150, 8)]       # seconds and number of moves for the engine, by how hard a node has been
def look(x, eng):                                 # examine a position with Black to move
    if x.asked != 1 or cost(x, {}) < 500:         # a hard position would only waste the prover's time
        if not prover(x.moves[:-1], [x.moves[-1]], a.long * (1 + 4 * (x.asked > 1))): x.won = True; return
    more(x, eng, max(x.asked, 1)); x.asked = max(x.asked, 1) + 1
def more(x, eng, level):
    for c, v in eng.ask(x.moves, *ASK[min(level, 3)]):
        old = [w for w in x.ways if w.moves[-1] == c]
        if old: old[0].value = v
        else: x.ways.append(All(x.moves + [c], v))
def expand(w, eng):
    todo = []
    with lock:
        for c in distinct(w.moves):
            if not node(w.moves + [c]).won: todo.append(c)
    left = prover(w.moves, todo, a.quick) if todo else []
    rest = []
    for c in left:
        r = node(w.moves + [c]); rest.append(r)
        if not r.ways and not r.won: more(r, eng, 0); r.asked = max(r.asked, 1)
    with lock:
        for c in todo:
            if c not in left: nodes[key(w.moves + [c])[0]].won = True
        w.open = rest


# ---------- saving and going on ----------
def save():
    with lock:
        write_book(a.state + ".book")
        d = [dict(m=x.moves, won=x.won, spent=round(x.spent, 1), asked=x.asked, ways=[dict(m=w.moves[-1], v=w.value, spent=round(w.spent, 1),
             open=None if w.open is None else [r.moves for r in w.open]) for w in x.ways]) for x in nodes.values() if x.ways or x.spent]
        json.dump(d, open(a.state + ".tmp", "w"))
    os.replace(a.state + ".tmp", a.state + ".json")
def restore():
    if not os.path.exists(a.state + ".json"): return
    for d in json.load(open(a.state + ".json")):
        x = node(d["m"]); x.won |= d["won"]; x.spent = d["spent"]; x.asked = d["asked"]
        for e in d["ways"]:
            w = All(x.moves + [e["m"]], e["v"]); w.spent = e["spent"]; x.ways.append(w)
            if e["open"] is not None: w.open = [node(m) for m in e["open"]]


os.makedirs(os.path.dirname(a.state) or ".", exist_ok=True)
for f in [f for p in a.known.split() for f in sorted(glob.glob(p))] + glob.glob(a.state + ".book"):
    for k, m in read_book(f).items(): pool.setdefault(k, m)
write_book(a.state + ".book"); restore(); settle()
start = [cell(m) for m in a.moves]
root = node(start) if len(start) % 2 == 0 else All(start, 0)
if isinstance(root, Choice) and root.asked > 8: root.asked = 0        # an earlier run looked at one of its moves only
if isinstance(root, All):                         # the first move is fixed: keep it in the tree as the only way of its parent
    top = node(start[:-1]); top.ways = [w for w in top.ways if w.moves[-1] == start[-1]] or [root]; root = top.ways[0]; top.asked = 9
done = lambda: root.won if isinstance(root, Choice) else root.open is not None and all(r.won for r in root.open)
t0 = time.time(); jobs = 0; log = open(a.state + ".log", "a")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()

also = [cell(m) for m in a.also.split() if isinstance(root, Choice) and all(cell(m) != w.moves[-1] for w in root.ways)]
halt = False
def quit(*_):
    global halt
    halt = True                                   # the workers finish their jobs, then everything is saved
signal.signal(signal.SIGINT, quit); signal.signal(signal.SIGTERM, quit)

def report():
    memo = {}; x = root
    if isinstance(x, Choice):
        ways = sorted(x.ways, key=lambda w: cost(w, memo)); line = "  ".join(f"{name(w.moves[-1])}:{cost(w, memo):.0f}s" + ("" if w.open is None else f"/{sum(not r.won for r in w.open)} open") for w in ways[:6])
        x = ways[0] if ways else None
    else: line = ""
    say(f"[{(time.time() - t0) / 60:.0f} min] {jobs} jobs, {len(pool)} positions proven, {sum(x.won for x in nodes.values())} of {len(nodes)} nodes won, guess {cost(root, memo):.0f}s  {line}")
    if x and x.open is not None:
        say(f"    after {name(x.moves[-1])}: " + "  ".join(f"{name(r.moves[-1])}:{cost(r, memo):.0f}s" + (f"({name(min(r.ways, key=lambda w: cost(w, memo)).moves[-1])})" if r.ways else "") for r in sorted(x.open, key=lambda r: -cost(r, memo)) if not r.won))

def worker(easy):
    global jobs
    eng = Engine()
    while also and not halt:
        with lock: c = also.pop() if also else None
        if c is None: break
        v = eng.ask(root.moves + [c], 8, 2)
        with lock: root.ways.append(All(root.moves + [c], -v[0][1] if v else 0))
    while not done() and not halt and time.time() - t0 < a.hours * 3600:
        with lock:
            j = pick(root, {}, [], easy)
            if j: j[1].busy = True
        if not j: time.sleep(0.3); continue
        kind, x, path = j; t = time.time()
        try: look(x, eng) if kind == "look" else expand(x, eng)
        except Exception as e: say(f"job failed: {kind} {' '.join(map(name, x.moves))}: {e!r}"); time.sleep(1)
        with lock:
            x.busy = False; jobs += 1; dt = time.time() - t
            for y in path: y.spent += dt
            settle(); write_book(a.state + ".book")
    if eng.p: eng.p.kill()

say(f"== {' '.join(a.moves)}: {len(pool)} positions known, {len(nodes)} nodes")
pool_threads = [threading.Thread(target=worker, args=(a.jobs > 2 and i == 0,), daemon=True) for i in range(a.jobs)]
for t in pool_threads: t.start()
last = time.time(); n = 0
while any(t.is_alive() for t in pool_threads):
    time.sleep(1)
    if time.time() - last > 60: last = time.time(); n += 1; report(); n % 2 or save()
save(); report(); say("SOLVED" if done() else "time is up")
sys.exit(not done())

"""Proves hard positions with two helpers: a strong engine that says where to look, and the prover that says what is true.

    python tools/deep.py state/f6-e5 --batch build/batch11 --net net/threat.net --guide net/guide11.net \
        --engine <folder with pbrain-rapfi> --known "books/11x11/*.book books/11x11/open/*.book" --hours 2 f6 e5

A tree of positions is kept in memory. Black, the attacker, is to move in a "choice" node: one good move is enough. An
"all" node is the position after such a move: every reply of White has to lose. To expand an "all" node the prover tries
all replies for a moment; most of them fall at once, and the engine says how good the others are. In a choice node the
engine names Black's best moves. Its scores give a guess of the work ahead, in seconds: for a choice the cheapest move,
for an "all" node the sum of its open replies. The program always goes on with the cheapest way to finish the whole proof, and
there with the hardest reply (one of the workers takes the easiest, to collect what is almost done). Work already done counts as a lower bound of the work ahead, so a line that keeps
resisting becomes less attractive than its alternatives.

This is job-level proof-number search (Wu et al., "Job-Level Proof-Number Search for Connect6", 2010) with the prover
and the engine as the jobs. The engine is only a compass: every win comes from the prover, all of them are collected in
<state>.book, and at the end prove --known <state>.book --cert ... and check decide.
The state is saved every two minutes; the same command goes on where it stopped.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, threading, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("state"); ap.add_argument("moves", nargs="+"); ap.add_argument("--batch", required=True); ap.add_argument("--net", required=True)
ap.add_argument("--guide", required=True); ap.add_argument("--engine", required=True); ap.add_argument("--known", default="")
ap.add_argument("--size", type=int, default=11); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--hours", type=float, default=1)
ap.add_argument("--also", default="", help="moves of Black to try in the first position besides those of the engine")
ap.add_argument("--last", type=int, default=0, help="stop when a move of Black leaves only so many open replies, and take the easiest replies first")
ap.add_argument("--engine-time", type=float, default=0.1, help="factor for the time of the engine")
ap.add_argument("--white", type=float, default=1.5); ap.add_argument("--replies", type=int, default=5, help="replies of White that the engine names")
ap.add_argument("--quick", type=float, default=0.15, help="seconds of the prover for each reply"); ap.add_argument("--enough", type=int, default=12, help="leave a move of Black alone once so many replies have resisted")
ap.add_argument("--long", type=float, default=1, help="seconds for a position that is looked at closely")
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
SYM_INV = [[m.index(c) for c in range(NC)] for m in SYM]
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
recent, base = {}, [0, 0]                         # what is not in the base file yet; the base files take turns
def read_book(file):
    head, body = open(file, "rb").read().split(b"\ndata\n", 1)
    return {body[i:i + 2 * B]: body[i + 2 * B:i + 2 * B + 1] for i in range(0, len(body), 2 * B + 1)}
def write_book(file, lines):
    with open(file + ".tmp", "wb") as o:
        o.write(f"gomoku-certificate 1\nsize {N}\nattacker black\nstart {' '.join(a.moves)}\nlines {len(lines)}\ndata\n".encode())
        o.write(b"".join(k + m for k, m in lines))
    os.replace(file + ".tmp", file)
def base_file(): return f"{a.state}.base{base[0] % 2}"
def new_base():                                   # the provers read the base file and what came after it
    with lock:
        base[0] += 1; write_book(base_file(), list(pool.items())); recent.clear()


# ---------- the two helpers ----------
def prover(moves, tries, seconds, me):            # tries each continuation (None: all that matter); returns those that Black does not win yet
    out, extra = f"{a.state}.{me}.out", f"{a.state}.{me}.new"
    with lock: known, lines = base_file(), list(recent.items())
    write_book(extra, lines)
    cmd = [a.batch, "--net", a.net, "--guide", a.guide, "--seconds", str(seconds), "--enough", str(a.enough), "--known", known, "--known", extra, "--book", out]
    text = subprocess.run(cmd + [name(c) for c in moves] + [":"] + ([name(c) for c in tries] if tries else ["all"]), capture_output=True, text=True).stdout.split("\n")
    if "done" not in text: raise RuntimeError("prover: " + " / ".join(text)[-200:])
    if "lost" in text: return None
    with lock:
        for k, m in read_book(out).items(): learn(k, m)
    return [cell(l.split()[0]) for l in text if " open " in l or " skipped" in l]
def learn(k, m):
    if k in pool: return
    pool[k] = recent[k] = m
    if k in nodes: win(nodes[k])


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
                self.send("YXSTOP")               # waits until the last search has really ended: until then commands are dropped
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
    if v > 5000: return 1 + (10000 - v) / 10
    if v < -5000: return 1e9
    return max(3, 2 ** min(18, 15.4 - v / 28))    # measured: 300 points 25 s, 250 points 80 s

class Choice:                                     # Black to move; value: how good the engine thinks it is for Black
    def __init__(self, moves, k): self.moves = moves; self.key = k; self.won = k in pool; self.value = None; self.spent = 0; self.asked = 0; self.ways = []; self.busy = False; self.up = []; self.cost = 0
class All:                                        # after Black's move: White to move
    def __init__(self, parent, move, value): self.parent = parent; self.moves = parent.moves + [move]; self.value = value; self.spent = 0; self.open = None; self.left = 0; self.full = False; self.busy = False; self.cost = 0

nodes = {}                                        # key -> Choice
def node(moves):
    k = key(moves)[0]
    if k not in nodes: nodes[k] = Choice(moves, k); refresh(nodes[k])
    return nodes[k]
def reckon(x):                                    # the guess of the work ahead, from the guesses below
    if isinstance(x, All):
        c = guess(x.value) * 1.5 if x.open is None else sum(r.cost for r in x.open if not r.won)
        if x.open is not None and not x.full: c = c * 1.3 + 5            # the replies that nobody has looked at yet
    elif x.won: return 0
    else: c = min((w.cost for w in x.ways), default=guess(x.value or 0))
    return max(c, x.spent)
def refresh(*todo):                               # brings the guesses up to date, upwards
    todo = list(todo)
    while todo:
        x = todo.pop(); c = reckon(x)
        if c != x.cost: x.cost = c; todo += [x.parent] if isinstance(x, All) else x.up
def win(x):                                       # carries a win upwards
    todo = [x]
    while todo:
        x = todo.pop(); x.won = True; x.cost = 0
        for w in x.up:
            w.left -= 1; p = w.parent
            if w.left == 0 and w.full and not p.won: p.won = True; todo.append(p); keep(w)
        refresh(*x.up)
def keep(w):                                      # every reply to w loses: w is a winning move
    p = w.parent
    if p.key not in pool: pool[p.key] = recent[p.key] = bytes([SYM[key(p.moves)[1]][w.moves[-1]]])
def open_up(w, replies, full):                    # the replies to work on; full: the prover has tried all others and they lose
    for r in replies:
        if w.open is None or r not in w.open: r.up.append(w)
    for r in w.open or []:
        if r not in replies: r.up.remove(w)
    w.open = replies; w.left = sum(not r.won for r in replies); w.full = full
    if w.left == 0 and full and not w.parent.won: keep(w); win(w.parent)
    refresh(w)

STEPS = [0, 20, 150, 1000, 8000]                  # after this much work below a position the engine looks again, longer
ASK = [(1.5, 3), (10, 5), (60, 6), (400, 8), (1500, 8)]                   # seconds and number of moves for the engine
def rest(w):                                      # the work until only a.last replies to this move are open
    if w.open is None: return w.cost
    return sum(sorted(r.cost for r in w.open if not r.won)[:max(0, w.left - a.last)])
def pick(x, path, easy=False):                    # the next job below x: (kind, node, path) or None if all are taken
    path = path + [x]
    if x.busy: return None
    if a.last and x is root and x.ways and x.spent < 1e9:
        for w in sorted(x.ways, key=rest)[:4]:
            j = pick(w, path, True)
            if j: return j
        return None
    if isinstance(x, Choice):
        if x.asked < len(STEPS) and x.spent >= STEPS[x.asked] or not x.ways: return "look", x, path
        ways = sorted(x.ways, key=lambda w: w.cost)
        for w in ways[:2]:
            if w.cost <= 4 * ways[0].cost and w.cost < 1e8:
                j = pick(w, path, easy)
                if j: return j
        return None
    if x.open is None or x.left == 0: return "expand", x, path
    for r in sorted((r for r in x.open if not r.won), key=lambda r: r.cost if easy else -r.cost):
        j = pick(r, path, easy)
        if j: return j
    return None

used = {}                                         # where the time goes
def timed(what, f, *args):
    s = time.time(); res = f(*args); used[what] = used.get(what, 0) + time.time() - s
    return res
def look(x, eng, me):                             # examine a position with Black to move
    if (x.value or 0) > 250 or x.asked:           # the prover first, where it has a chance
        if not timed("prover, one position", prover, x.moves[:-1], [x.moves[-1]], a.long * (1 + 2 * min(x.asked, 2)), me):
            with lock:
                if not x.won: win(x)              # won by threats alone: such positions are not in the book
            return
    s, n = ASK[min(x.asked, len(ASK) - 1)]
    says = timed("engine, black", eng.ask, x.moves, s * a.engine_time, n)
    with lock:
        for c, v in says:
            old = [w for w in x.ways if w.moves[-1] == c]
            if old: old[0].value = v; refresh(old[0])
            else: x.ways.append(All(x, c, v)); refresh(x.ways[-1])
        x.asked += 1
        if x.ways: x.value = max(w.value for w in x.ways)
def expand(w, eng, me):                           # first the replies that the engine likes best; when they are done, all others
    if w.open is None:
        says = {c: -v for c, v in timed("engine, white", eng.ask, w.moves, a.white * a.engine_time, a.replies)}
        if says: w.value = min(says.values())
        left = list(says)
        if left and w.value > 200: left = timed("prover, best replies", prover, w.moves, left, a.quick, me)
    else: says = {}; left = timed("prover, all replies", prover, w.moves, None, a.quick, me)
    with lock:
        if left is None: w.value = -9999; w.open = None; refresh(w); return             # White wins or is not stopped: a bad move
        full = w.open is not None
        replies = [node(w.moves + [c]) for c in left]
        for c, r in zip(left, replies):
            if r.value is None: r.value = says.get(c, w.value + 100); refresh(r)
        open_up(w, replies, full)


# ---------- saving and going on ----------
def save():
    with lock:
        write_book(a.state + ".book", list(pool.items()))
        d = [dict(m=x.moves, won=x.won, v=x.value, spent=round(x.spent, 1), asked=x.asked, ways=[dict(m=w.moves[-1], v=w.value, spent=round(w.spent, 1),
             full=w.full, open=None if w.open is None else [r.moves for r in w.open]) for w in x.ways]) for x in nodes.values() if x.ways or x.spent or x.value is not None and not x.won]
        json.dump(d, open(a.state + ".tmp", "w"))
    os.replace(a.state + ".tmp", a.state + ".json")
def restore():
    if not os.path.exists(a.state + ".json"): return
    for d in json.load(open(a.state + ".json")):
        x = node(d["m"]); x.won |= d["won"]; x.spent = d["spent"]; x.asked = d["asked"]; x.value = d.get("v")
        turn = SYM.index([SYM_INV[key(x.moves)[1]][c] for c in SYM[key(d["m"])[1]]]) if x.moves != d["m"] else 0    # met before in another orientation
        for e in d["ways"]:
            w = All(x, SYM[turn][e["m"]], e["v"]); w.spent = e["spent"]; x.ways.append(w)
            if e["open"] is not None: open_up(w, [node([SYM[turn][c] for c in m]) for m in e["open"]], e.get("full", True))
    refresh(*[w for x in nodes.values() for w in x.ways], *nodes.values())


os.makedirs(os.path.dirname(a.state) or ".", exist_ok=True)
for f in [f for p in a.known.split() for f in sorted(glob.glob(p))] + glob.glob(a.state + ".book"):
    for k, m in read_book(f).items(): pool.setdefault(k, m)
new_base(); restore()
start = [cell(m) for m in a.moves]
root = node(start) if len(start) % 2 == 0 else None
if not root:                                      # Black's last move is given: it hangs in the tree as one way of its parent
    top = node(start[:-1]); root = next((w for w in top.ways if w.moves[-1] == start[-1]), None)
    if not root: root = All(top, start[-1], 0); top.ways.append(root); refresh(root)
def done():
    if isinstance(root, All): return root.full and root.left <= a.last
    return root.won or a.last and any(w.full and w.left <= a.last for w in root.ways)
t0 = time.time(); jobs = 0; log = open(a.state + ".log", "a")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()

also = [cell(m) for m in a.also.split() if isinstance(root, Choice) and all(cell(m) != w.moves[-1] for w in root.ways)]
halt = False
def quit(*_):
    global halt
    halt = True                                   # the workers finish their jobs, then everything is saved
signal.signal(signal.SIGINT, quit); signal.signal(signal.SIGTERM, quit)

def report():
    x = root
    if isinstance(x, Choice):
        ways = sorted(x.ways, key=rest if a.last else lambda w: w.cost); line = "  ".join(f"{name(w.moves[-1])}:{w.cost:.0f}s" + ("" if w.open is None else f"/{w.left} open") for w in ways[:7])
        x = ways[0] if ways else None
    else: line = ""
    say(f"[{(time.time() - t0) / 60:.0f} min] {jobs} jobs, {len(pool)} positions proven, {sum(x.won for x in nodes.values())} of {len(nodes)} nodes won, guess {root.cost:.0f}s  {line}")
    if x and x.open is not None:
        say(f"    after {name(x.moves[-1])}: " + "  ".join(f"{name(r.moves[-1])}:{r.cost:.0f}s" + (f"({name(min(r.ways, key=lambda w: w.cost).moves[-1])})" if r.ways else "") for r in sorted(x.open, key=lambda r: -r.cost) if not r.won))
    say("    time: " + ", ".join(f"{k} {v / max(1, sum(used.values())):.0%}" for k, v in used.items()))

def worker(me):
    global jobs
    eng = Engine(); easy = a.jobs > 2 and me == 0
    while also and not halt:
        with lock: c = also.pop() if also else None
        if c is None: break
        v = eng.ask(root.moves + [c], 8 * a.engine_time, 2)
        with lock: root.ways.append(All(root, c, -v[0][1] if v else 0)); refresh(root.ways[-1])
    while not done() and not halt and time.time() - t0 < a.hours * 3600:
        with lock:
            j = pick(root, [], easy)
            if j: j[1].busy = True
        if not j: time.sleep(0.05); continue
        kind, x, path = j; t = time.time()
        try: look(x, eng, me) if kind == "look" else expand(x, eng, me)
        except Exception as e: say(f"job failed: {kind} {' '.join(map(name, x.moves))}: {e!r}"); time.sleep(1)
        with lock:
            x.busy = False; jobs += 1; dt = time.time() - t
            for y in reversed(path): y.spent += dt; refresh(y)
            if len(recent) > 3000: new_base()
    if eng.p: eng.p.kill()

say(f"== {' '.join(a.moves)}: {len(pool)} positions known, {len(nodes)} nodes")
pool_threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(a.jobs)]
for t in pool_threads: t.start()
last = time.time(); n = 0
while any(t.is_alive() for t in pool_threads):
    time.sleep(1)
    if time.time() - last > 60: last = time.time(); n += 1; report(); n % 2 or save()
save(); report(); say("SOLVED" if done() else "time is up")
for f in glob.glob(glob.escape(a.state) + ".*"):
    if re.search(r"\.(base\d|\d+\.(out|new))$", f): os.remove(f)      # the files shared with the provers
sys.exit(not done())

"""Asks the engine which way the wind blows: how good is a position for Black if both sides look far ahead?

    python tools/compass.py state/f7-g5-e7 --engine <folder with pbrain-rapfi> --minutes 60 f6 f7 g5 e7

This proves nothing. It shows where a win is likely, and so where deep.py is worth its time. Best-first minimax search
(Korf and Chickering, 1996): every position in a growing tree has been scored by the engine for a moment; the program
always goes to the end of the line that is best for both sides so far, and looks one step further there. In a position
that Black wins the score climbs, and soon the engine sees the end. Where White can hold it sinks towards 0.
Positions that are visited often are asked about again, for longer and with more moves.
The state is saved every minute; the same command goes on where it stopped.
"""
import argparse, json, os, signal, sys, threading, time
from rapfi import Board, Engine

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("state"); ap.add_argument("moves", nargs="*"); ap.add_argument("--engine", required=True); ap.add_argument("--size", type=int, default=11)
ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--seconds", type=float, default=1, help="for each position")
ap.add_argument("--best", type=int, default=6, help="moves that the engine names in each position")
a = ap.parse_args()
board = Board(a.size); SYM, INV, name, key = board.SYM, board.INV, board.name, board.key
AGAIN = [(40, 6, 2), (300, 25, 4), (2500, 100, 6)]          # after so many visits: so many times longer, so many moves more
SURE = 9000                                      # scores beyond this are forced wins


class Node:                                       # moves: cell -> [score for the side to move when asked, key of the next position]
    def __init__(self, stones): self.stones = stones; self.moves = {}; self.value = self.best = None; self.busy = False; self.up = set(); self.jobs = self.visits = self.level = 0
nodes, lock = {}, threading.RLock()
def node(stones):
    k = key(stones)[0]
    if k not in nodes: nodes[k] = Node(stones)
    return nodes[k]
def now(score, k):                                # what a move is worth by now
    y = nodes.get(k)
    return score if y is None or y.value is None else -y.value
def update(x):                                    # brings the values up to date, upwards
    todo = [x]
    for _ in range(20000):
        if not todo: break
        x = todo.pop()
        if not x.moves: continue
        v, c = max((now(*m), c) for c, m in x.moves.items())
        if v != x.value: todo += [nodes[k] for k in x.up]
        x.value, x.best = v, c
def turned(x, stones, c):                         # the move c of node x on the board as it lies in `stones`
    return INV[key(stones)[1]][SYM[key(x.stones)[1]][c]]
def line(stones, n):                              # the best line from here
    stones = list(stones); out = []
    while len(out) < n and (x := nodes.get(key(stones)[0])) and x.moves:
        out.append(turned(x, stones, x.best)); stones.append(out[-1])
    return out

def learn(x, says):
    for c, v in says: x.moves[c] = (v, key(x.stones + [c])[0])
    x.level += 1; me = key(x.stones)[0]
    for v, k in x.moves.values():
        if k in nodes: nodes[k].up.add(me)
def save():
    with lock: d = [dict(m=x.stones, s=x.visits, l=x.level, k={c: m[0] for c, m in x.moves.items()}) for x in nodes.values() if x.moves]
    json.dump(d, open(a.state + ".tmp", "w")); os.replace(a.state + ".tmp", a.state + ".json")
def restore():
    if not os.path.exists(a.state + ".json"): return
    for d in json.load(open(a.state + ".json")):
        x = node(d["m"]); x.moves = {int(c): (v, key(d["m"] + [int(c)])[0]) for c, v in d["k"].items()}; x.visits, x.level = d["s"], d["l"]
    for k, x in list(nodes.items()):
        for v, y in x.moves.values():
            if y in nodes: nodes[y].up.add(k)
    for x in sorted(nodes.values(), key=lambda x: -len(x.stones)): update(x)

def choose():                                     # down the best line; where others are at work it counts as a bit worse
    stones, path = list(root), []
    while True:
        x = node(stones)
        if path: x.up.add(path[-1])
        path.append(key(stones)[0])
        if not x.moves: return None if x.busy else (x, path)
        if not x.busy and 0 < x.level <= len(AGAIN) and x.visits >= AGAIN[x.level - 1][0]: return x, path
        def worth(c):
            y = nodes.get(x.moves[c][1])
            return now(*x.moves[c]) - (15 * y.jobs + 60 * y.busy if y else 0)
        c = max(x.moves, key=worth)
        if abs(now(*x.moves[c])) > SURE: return None
        stones.append(turned(x, stones, c))

root = [board.cell(m) for m in a.moves]; t0 = time.time(); asked = 0; halt = False
def decided(): return (x := nodes.get(key(root)[0])) and x.value is not None and abs(x.value) > SURE
def worker():
    global asked
    eng = Engine(a.engine, board, 1024)
    while not halt and not decided() and time.time() - t0 < a.minutes * 60:
        with lock:
            job = choose()
            if job:
                job[0].busy = True
                for k in job[1]: nodes[k].jobs += 1
        if not job: time.sleep(0.05); continue
        x, path = job; depth = len(x.stones) - len(root)
        if x.level: says = eng.ask(x.stones, a.seconds * AGAIN[x.level - 1][1], a.best + AGAIN[x.level - 1][2])
        else: says = eng.ask(x.stones, a.seconds * (10 if depth == 0 else 4 if depth <= 2 else 1), a.best * 2 + 2 if depth == 0 else a.best)
        with lock:
            for k in path: nodes[k].jobs -= 1; nodes[k].visits += 1
            x.busy = False; asked += 1
            if says: learn(x, says)
            for k in reversed(path): update(nodes[k])
    eng.close()

def report():
    with lock:
        x = nodes.get(key(root)[0])
        if x is None or not x.moves: return
        rows = sorted(((now(v, k), v, turned(x, root, c)) for c, (v, k) in x.moves.items()), reverse=True)
        print(f"[{(time.time() - t0) / 60:.0f} min] {asked} positions scored, {len(nodes)} in the tree; points for {'White' if len(root) % 2 else 'Black'}, who is to move:", flush=True)
        for v, first, c in rows: print(f"    {name(c):4s}{v:7.0f}  (at first {first:.0f})  {' '.join(map(name, line(root + [c], 14)))}", flush=True)
def quit(*_):
    global halt
    halt = True
signal.signal(signal.SIGINT, quit); signal.signal(signal.SIGTERM, quit)
os.makedirs(os.path.dirname(a.state) or ".", exist_ok=True); restore()
workers = [threading.Thread(target=worker, daemon=True) for _ in range(a.jobs)]
for t in workers: t.start()
last = time.time()
while any(t.is_alive() for t in workers):
    time.sleep(1)
    if time.time() - last > 60: last = time.time(); report(); save()
save(); report()
if decided(): print("the engine sees a forced win for " + ("the side to move" if nodes[key(root)[0]].value > 0 else "the other side"))

"""Shared by deep.py and compass.py: board coordinates, and the engine Rapfi, which names good moves and gives scores.

The engine never proves anything; it only says where to look. It speaks the Gomocup protocol, and YXNBEST asks for
several moves at once. On boards smaller than 13x13 its network has to be unlocked first: see rapfi_11x11.patch.
"""
import os, re, subprocess, threading


class Board:                                      # cells are numbered row by row, moves are written like f6; a pass is -1
    def __init__(self, n):
        self.N, self.NC, self.B = n, n * n, (n * n + 7) // 8
        self.SYM = []                             # the 8 symmetries, in the order of the books
        for k in range(8):
            m = []
            for c in range(n * n):
                r, q = divmod(c, n)
                r, q = (n - 1 - r if k & 1 else r), (n - 1 - q if k & 2 else q)
                m.append(q * n + r if k & 4 else r * n + q)
            self.SYM.append(m)
        self.INV = [[m.index(c) for c in range(n * n)] for m in self.SYM]
    def cell(self, s): return -1 if s == "pass" else (int(s[1:]) - 1) * self.N + ord(s[0]) - 97
    def name(self, c): return "pass" if c < 0 else chr(97 + c % self.N) + str(c // self.N + 1)
    def key(self, moves):                         # the position as the books write it, and the symmetry that leads there
        best = None
        for k, m in enumerate(self.SYM):
            w = [0, 0]
            for i, c in enumerate(moves):
                if c >= 0: w[i & 1] |= 1 << m[c]
            s = w[0].to_bytes(self.B, "little") + w[1].to_bytes(self.B, "little")
            if best is None or s < best[0]: best = (s, k)
        return best


def score(s):                                     # points for the side to move; a forced win in n moves counts 10000 - n
    m = re.match(r"([+-])M(\d+)", s)
    if m: return 10000 - int(m[2]) if m[1] == "+" else int(m[2]) - 10000
    return float(s)


class Engine:
    def __init__(self, folder, board, memory=512): self.folder, self.board, self.memory, self.p = folder, board, memory, None
    def send(self, s): self.p.stdin.write((s + "\n").encode()); self.p.stdin.flush()
    def line(self):
        l = self.p.stdout.readline()
        if not l: raise OSError("the engine has stopped")
        return l.decode(errors="replace").strip()
    def start(self):
        self.p = subprocess.Popen([os.path.join(self.folder, "pbrain-rapfi" + (".exe" if os.name == "nt" else ""))], cwd=self.folder,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.send(f"START {self.board.N}")
        while self.line() != "OK": pass
        for c in ("rule 0", "thread_num 1", f"max_memory {self.memory << 20}", "timeout_match 1000000000"): self.send("INFO " + c)
    def ask(self, moves, seconds, best):          # -> [(move, score)], the best first
        n, cell = self.board.N, self.board.cell
        for attempt in (1, 2):
            if self.p is None: self.start()
            guard = threading.Timer(3 * seconds + 20, self.p.kill); guard.start()
            try:
                self.send("YXSTOP")               # waits until the last search has really ended: until then commands are dropped
                self.send("ABOUT")
                while "name=" not in self.line(): pass
                self.send(f"INFO timeout_turn {int(seconds * 1000)}"); self.send("YXBOARD")
                for i, c in enumerate(moves):
                    if c >= 0: self.send(f"{c % n},{c // n},{1 if i % 2 == len(moves) % 2 else 2}")
                self.send("DONE"); self.send(f"YXNBEST {best}")
                found = {}
                while True:
                    l = self.line(); m = re.match(r"MESSAGE \((\d+)\) (\S+) \| \S+ \| (\w+)", l)
                    if m: found[int(m[1])] = (cell(m[3].lower()), score(m[2]))
                    m = re.match(r"MESSAGE Depth \S+ \| Eval (\S+) \|.*\| (\w+)", l)
                    if m: found[0] = (cell(m[2].lower()), score(m[1]))
                    m = re.match(r"^(\d+),(\d+)( \d+,\d+)*$", l)
                    if m: found = found or {0: (int(m[2]) * n + int(m[1]), 9999)}; break
                out = {}
                for c, v in found.values(): out[c] = max(v, out.get(c, -1e9))
                return sorted(out.items(), key=lambda x: -x[1])
            except (OSError, ValueError): self.p = None
            finally: guard.cancel()
        return []
    def close(self):
        if self.p: self.p.kill()

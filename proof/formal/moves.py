"""The attacker's moves for the formally verified checker, one list for each position.

    python moves.py pack <folder with *.moves>     lists written by export.cpp -> moves/<name>.xz
    python moves.py unpack [name ...]              moves/<name>.xz -> build/Moves_<name>.v, build/Won_<name>.v

The name of a list is the position: f6-c3 means after 1.f6 c3, and the side to move has a win. If the file
moves/left_out.txt names the list, it is the other way round: the side that has just moved wins, whatever the other side
replies, except perhaps for the replies written there. (f6-e5-g5: e7 means that after 1.f6 e5 2.g5 Black wins against
every reply but e7.)

Nothing here has to be trusted. If a list were wrong, Coq would refuse the file Won_<name>.v.
"""
import glob, lzma, os, sys

here = os.path.dirname(os.path.abspath(__file__))
what, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
cell = lambda m: (int(m[1:]) - 1, ord(m[0]) - 97)                                    # (row, column)
number = lambda m: "{}%uint63".format(11 * cell(m)[0] + cell(m)[1])
numbers = lambda ms: "[" + "; ".join(map(number, ms)) + "]"
cells = lambda ms, more="": "[" + "; ".join(["({}, {})".format(*cell(m)) for m in ms] + ([more] if more else [])) + "]%Z"

HEAD = """(* {about}. Here Coq itself runs the checker; written by moves.py *)
From Coq Require Import ZArith List Uint63.
Require Import Game Value Bits Position Moves_{file}.
Import ListNotations.
"""
TO_MOVE = HEAD + """Lemma accepted : accepts moves {a} {d} = true.
Proof. vm_cast_no_check (eq_refl true). Qed.
Theorem won : black_wins (after {line}).
Proof.
  apply (accepts_sound moves {a} {d} _ accepted). apply same_boards; [now apply after_tidy | apply abs_tidy | now vm_compute].
Qed.
"""
OTHERS = HEAD + """Lemma accepted : accepts_but moves {a} {d} {x} {skip} = true.
Proof. vm_cast_no_check (eq_refl true). Qed.
Lemma left_out : map cell_of {skip} = {out}.
Proof. now vm_compute. Qed.
"""
BLACK = OTHERS + """Theorem others_lose r : legal (after {line}) r -> ~ In r {out} -> black_wins (after {line_r}).
Proof.
  intros L N. change (black_wins (place (after {line}) r White)). apply (black_wins_others moves {a} {d} {x} {skip} accepted); [| exact L |].
  - apply same_boards; [now apply after_tidy | apply abs_tidy | now vm_compute].
  - rewrite left_out. exact N.
Qed.
Theorem enough : (forall r, In r {out} -> black_wins (after {line_r})) -> black_wins (after {start}).
Proof.
  intros W. apply (black_wins_before moves {a} {d} {x} {skip} accepted); [| now vm_compute |].
  - apply same_boards; [now apply after_tidy | apply abs_tidy | now vm_compute].
  - rewrite left_out. exact W.
Qed.
"""
WHITE = OTHERS + """(* the checker has seen the board with the colours exchanged *)
Theorem others_lose r : legal (after {line}) r -> ~ In r {out} -> can_win White (after {line_r}).
Proof.
  intros L N. change (can_win White (place (after {line}) r Black)). apply (white_wins_others moves {a} {d} {x} {skip} accepted); [| exact L |].
  - apply same_boards; [now apply after_tidy | apply exchange_tidy, abs_tidy | now vm_compute].
  - rewrite left_out. exact N.
Qed.
"""

def played(line): return " ".join((f"{i // 2 + 1}." if i % 2 == 0 else "") + m for i, m in enumerate(line))
def left_out():
    try: return {n: r.split() for n, r in (l.split(":") for l in open("moves/left_out.txt") if l.strip())}
    except FileNotFoundError: return {}

def write(name, data, out):
    file, line = name.replace("-", "_"), name.split("-")
    if out is None:                                # the attacker is to move: Black
        assert len(line) % 2 == 0; text, attacker, defender = TO_MOVE, line[0::2], line[1::2]; about = f"{played(line)}: Black can force a win"
        won = text.format(about=about, file=file, a=numbers(attacker), d=numbers(defender), line=cells(line))
    else:                                          # the attacker has just moved
        black = len(line) % 2 == 1; text, attacker, defender = (BLACK, line[0::2], line[1::2]) if black else (WHITE, line[1::2], line[0::2])
        about = f"{played(line)}: {'Black' if black else 'White'} can force a win after every reply" + (" except " + " ".join(out) if out else "")
        won = text.format(about=about, file=file, a=numbers(attacker[:-1]), d=numbers(defender), x=number(attacker[-1]), skip=numbers(out), out=cells(out),
                          line=cells(line), line_r=cells(line, "r"), start=cells(line[:-1]))
    words = [sum(x << 7 * j for j, x in enumerate(data[i:i + 8])) for i in range(0, len(data), 8)]
    lines = ";\n".join("; ".join(map(str, words[i:i + 8])) for i in range(0, len(words), 8))
    with open(f"build/Moves_{file}.v", "w") as o:
        o.write(f"(* list {name}: {len(data)} moves of the attacker, eight in each number; written by moves.py *)\n"
                f"From Coq Require Import Uint63 PArray.\nOpen Scope uint63_scope.\nOpen Scope array_scope.\nDefinition moves : array int := [|{lines} | 0 |].\n")
    with open(f"build/Won_{file}.v", "w") as o: o.write(won)

if what == "pack":
    files = sorted(glob.glob(os.path.join(os.path.abspath(rest[0]), "*.moves"))); os.chdir(here); os.makedirs("moves", exist_ok=True); out = left_out()
    for f in files:
        name = os.path.basename(f)[:-6]; data = lzma.compress(open(f, "rb").read(), preset=9 | lzma.PRESET_EXTREME)
        open(f"moves/{name}.xz", "wb").write(data); print(name, len(data), "bytes")
        if os.path.exists(f[:-6] + ".left_out"): out[name] = open(f[:-6] + ".left_out").read().split()
    with open("moves/left_out.txt", "w") as o: o.write("".join(f"{n}: {' '.join(r)}\n" for n, r in sorted(out.items())))
elif what == "unpack":
    os.chdir(here); os.makedirs("build", exist_ok=True); out = left_out()
    for name in rest or sorted(os.path.basename(f)[:-3] for f in glob.glob("moves/*.xz")): write(name, lzma.decompress(open(f"moves/{name}.xz", "rb").read()), out.get(name))
else: print(__doc__); sys.exit(2)

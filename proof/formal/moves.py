"""Black's moves for the formally verified checker: one list for each of White's first replies.

    python moves.py pack <folder with *.moves>     raw lists written by export.cpp -> moves/<reply>.xz
    python moves.py unpack [reply ...]             moves/<reply>.xz -> build/Moves_<reply>.v, build/Won_<reply>.v

Nothing here has to be trusted. If a list were wrong, Coq would refuse the file Won_<reply>.v.
"""
import glob, lzma, os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
what, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]

if what == "pack":
    os.makedirs("moves", exist_ok=True)
    for f in sorted(glob.glob(os.path.join(rest[0], "*.moves"))):
        name = os.path.basename(f)[:-6]
        data = lzma.compress(open(f, "rb").read(), preset=9 | lzma.PRESET_EXTREME)
        open(f"moves/{name}.xz", "wb").write(data)
        print(name, len(data), "bytes")
elif what == "unpack":
    os.makedirs("build", exist_ok=True)
    for name in rest or sorted(os.path.basename(f)[:-3] for f in glob.glob("moves/*.xz")):
        m = lzma.decompress(open(f"moves/{name}.xz", "rb").read())
        col, row = ord(name[0]) - 97, int(name[1:]) - 1
        numbers = [sum(x << 7 * j for j, x in enumerate(m[i:i + 8])) for i in range(0, len(m), 8)]
        lines = ";\n".join("; ".join(map(str, numbers[i:i + 8])) for i in range(0, len(numbers), 8))
        with open(f"build/Moves_{name}.v", "w") as o:
            o.write(f"(* 1.f6 {name}: {len(m)} moves of Black, eight in each number; written by moves.py *)\n"
                    f"From Coq Require Import Uint63 PArray.\nOpen Scope uint63_scope.\nOpen Scope array_scope.\n"
                    f"Definition moves : array int := [|{lines} | 0 |].\n")
        with open(f"build/Won_{name}.v", "w") as o:
            o.write(f"(* After 1.f6 {name} Black can force a win. Here Coq itself runs the checker; written by moves.py *)\n"
                    f"From Coq Require Import ZArith Uint63.\nRequire Import Game Bits Symmetry Start Moves_{name}.\n"
                    f"Lemma accepted : accepts moves {11 * row + col}%uint63 = true.\nProof. vm_cast_no_check (eq_refl true). Qed.\n"
                    f"Theorem won : black_wins (opening ({row}, {col})%Z).\n"
                    f"Proof. exact (accepts_sound moves {11 * row + col}%uint63 (eq_refl true) (eq_refl false) accepted). Qed.\n")
else:
    print(__doc__); sys.exit(2)

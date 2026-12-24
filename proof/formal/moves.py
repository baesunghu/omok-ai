"""Black's moves for the formally verified checker: one list for each of White's first replies.

    python moves.py pack <folder with *.moves>     raw lists written by export.cpp -> moves/<reply>.xz
    python moves.py unpack [reply ...]             moves/<reply>.xz -> build/Moves_<reply>.v, build/Won_<reply>.v

A list called e5-g5-e7 belongs to the position after 1.f6 e5 2.g5 and answers every reply of White except e7.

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
        cells = [(int(c[1:]) - 1, ord(c[0]) - 97) for c in name.split("-")]        # (row, column)
        number, text = [11 * r + c for r, c in cells], [f"({r}, {c})" for r, c in cells]
        words = [sum(x << 7 * j for j, x in enumerate(m[i:i + 8])) for i in range(0, len(m), 8)]
        lines = ";\n".join("; ".join(map(str, words[i:i + 8])) for i in range(0, len(words), 8))
        file = name.replace("-", "_"); about = f"1.f6 {name}" if len(cells) == 1 else "1.f6 {} 2.{}, all replies except {}".format(*name.split("-"))
        with open(f"build/Moves_{file}.v", "w") as o:
            o.write(f"(* {about}: {len(m)} moves of Black, eight in each number; written by moves.py *)\n"
                    f"From Coq Require Import Uint63 PArray.\nOpen Scope uint63_scope.\nOpen Scope array_scope.\n"
                    f"Definition moves : array int := [|{lines} | 0 |].\n")
        with open(f"build/Won_{file}.v", "w") as o:
            if len(cells) == 1:
                o.write(f"(* After 1.f6 {name} Black can force a win. Here Coq itself runs the checker; written by moves.py *)\n"
                        f"From Coq Require Import ZArith Uint63.\nRequire Import Game Bits Symmetry Start Moves_{file}.\n"
                        f"Lemma accepted : accepts moves {number[0]}%uint63 = true.\nProof. vm_cast_no_check (eq_refl true). Qed.\n"
                        f"Theorem won : black_wins (opening {text[0]}%Z).\n"
                        f"Proof. exact (accepts_sound moves {number[0]}%uint63 (eq_refl true) (eq_refl false) accepted). Qed.\n")
            else:
                n = " ".join(f"{x}%uint63" for x in number); after = f"three {text[0]}%Z {text[1]}%Z"
                o.write(f"(* {about}: Black can force a win. Here Coq itself runs the checker; written by moves.py *)\n"
                        f"From Coq Require Import ZArith Uint63.\nRequire Import Game Bits Symmetry Start Except Moves_{file}.\n"
                        f"Lemma accepted : accepts_but moves {n} = true.\nProof. vm_cast_no_check (eq_refl true). Qed.\n"
                        f"Theorem others_lose r : legal ({after}) r -> r <> {text[2]}%Z -> black_wins (place ({after}) r White).\n"
                        f"Proof. exact (accepts_but_sound moves {n} (eq_refl true) (eq_refl false) accepted r). Qed.\n"
                        f"Theorem enough : black_wins (place ({after}) {text[2]}%Z White) -> black_wins (opening {text[0]}%Z).\n"
                        f"Proof. exact (one_reply_is_left moves {n} (eq_refl true) (eq_refl false) accepted). Qed.\n")
else:
    print(__doc__); sys.exit(2)

"""Puts several books into one file, for example everything a campaign has found so far.

    python merge_books.py out.book [--without "books/11x11/*.book"] "camp/f7-g5/*.book" "camp/f7-g5/*.part"

Positions that are already in the --without books are left out. When two books know different moves for a position, the
first one is kept: each move wins, and the positions it leads to are in the result as well. The prover and check.cpp
never take a book on trust; it only tells them where to look first.
"""
import argparse, glob

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("books", nargs="+"); ap.add_argument("--without", default="")
a = ap.parse_args()


def read(file):
    data = open(file, "rb").read()
    head, body = data.split(b"\ndata\n", 1)
    head = dict(l.split(" ", 1) for l in head.decode().splitlines())
    step = 2 * ((int(head["size"]) ** 2 + 7) // 8) + 1
    assert len(body) == step * int(head["lines"]), file
    return head, {body[i:i + step - 1]: body[i + step - 1:i + step] for i in range(0, len(body), step)}


old = {}
for f in glob.glob(a.without): old.update(read(f)[1])
new, first = {}, None
for f in sorted(f for p in a.books for f in glob.glob(p)):
    head, lines = read(f)
    first = first or head
    assert head["size"] == first["size"] and head["attacker"] == first["attacker"], f
    for k, m in lines.items():
        if k not in old: new.setdefault(k, m)
start = first["start"].split()
with open(a.out, "wb") as o:
    o.write(f"gomoku-certificate 1\nsize {first['size']}\nattacker {first['attacker']}\nstart {' '.join(start)}\nlines {len(new)}\ndata\n".encode())
    for k in sorted(new): o.write(k + new[k])
print(f"{a.out}: {len(new)} positions")

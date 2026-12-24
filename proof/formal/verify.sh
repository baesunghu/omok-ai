#!/bin/bash
# Checks everything with Coq (version 8.18; Debian/Ubuntu: apt install coq) and prints the assumptions at the end.
#   ./verify.sh                 all lists, then the theorems in Main.v
#   ./verify.sh f6-c3 f6-b1     only these lists; the names are explained in moves.py
#   JOBS=8 ./verify.sh          number of parallel runs (default: number of cores); each needs about 0.5 GB of memory
set -e
cd "$(dirname "$0")"
coq() { coqc -q -R . "" "$@"; }
one() {
    local t=$SECONDS f=${1//-/_}
    local what=$(sed -n '1s/^(\* \(.*\)\. Here Coq.*/\1/p' "build/Won_$f.v")          # its first line says what it proves
    coq build/Moves_$f.v && coq build/Won_$f.v && echo "$what, checked by Coq in $((SECONDS - t)) s" || { echo "$1: FAILED"; exit 255; }
}
export -f coq one
for f in Game Value Bits Symmetry Checker Position; do echo "$f.v"; coq $f.v; done
python3 moves.py unpack "$@"
names=${*:-$(cd moves && ls *.xz | sed 's/\.xz$//')}
printf '%s\n' $names | xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one {}'
if [ $# = 0 ]; then echo "Main.v"; coq Main.v; fi

#!/bin/bash
# Checks everything with Coq (version 8.18; Debian/Ubuntu: apt install coq) and prints the assumptions at the end.
#   ./verify.sh                 all replies, then the theorems in Main.v
#   ./verify.sh c3 b1           only these replies of White
#   ./verify.sh e5-g5-e7        after 1.f6 e5 2.g5: every reply of White except e7
#   JOBS=8 ./verify.sh          number of parallel runs (default: number of cores); each needs about 0.5 GB of memory
set -e
cd "$(dirname "$0")"
coq() { coqc -q -R . "" "$@"; }
one() {
    local t=$SECONDS f=${1//-/_} a b c what="1.f6 $1: Black wins"
    IFS=- read -r a b c <<< "$1"; [ -z "$b" ] || what="1.f6 $a 2.$b: Black wins after every reply except $c"
    coq build/Moves_$f.v && coq build/Won_$f.v && echo "$what, checked by Coq in $((SECONDS - t)) s" || { echo "1.f6 $1: FAILED"; exit 255; }
}
export -f coq one
for f in Game Value Bits Symmetry Checker Start Except; do echo "$f.v"; coq $f.v; done
python3 moves.py unpack "$@"
names=${*:-$(ls moves | sed 's/\.xz$//')}
printf '%s\n' $names | xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one {}'
if [ $# = 0 ]; then echo "Main.v"; coq Main.v; fi

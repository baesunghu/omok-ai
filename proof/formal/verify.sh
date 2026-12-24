#!/bin/bash
# Checks everything with Coq (version 8.18; Debian/Ubuntu: apt install coq) and prints the assumptions at the end.
#   ./verify.sh                 all replies, then the theorems in Main.v
#   ./verify.sh c3 b1           only these replies of White
#   JOBS=8 ./verify.sh          number of parallel runs (default: number of cores); each needs about 0.5 GB of memory
set -e
cd "$(dirname "$0")"
coq() { coqc -q -R . "" "$@"; }
one() {
    local t=$SECONDS
    coq build/Moves_$1.v && coq build/Won_$1.v && echo "1.f6 $1: Black wins, checked by Coq in $((SECONDS - t)) s" || { echo "1.f6 $1: FAILED"; exit 255; }
}
export -f coq one
for f in Game Bits Symmetry Checker Start; do echo "$f.v"; coq $f.v; done
python3 moves.py unpack "$@"
names=${*:-$(ls moves | sed 's/\.xz$//')}
printf '%s\n' $names | xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one {}'
if [ $# = 0 ]; then echo "Main.v"; coq Main.v; fi

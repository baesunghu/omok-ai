#!/bin/bash
# Lets Coq check everything (version 8.18; Debian/Ubuntu: apt install coq) and prints the assumptions at the end.
#   ./verify.sh                 the main theorem: White's 65 replies to 1.f5 (the lists f5-*), then Main.v
#   ./verify.sh centre          what is known about 1.f6: the lists f6-*, then Centre.v
#   ./verify.sh f5-a1 f6-b1     only these lists; the names are explained in moves.py
#   JOBS=8 ./verify.sh          number of parallel runs (default: number of cores); each needs 0.5 to 1 GB of memory
set -e
cd "$(dirname "$0")"
coq() { coqc -q -R . "" "$@"; }
one() {
    local t=$SECONDS f=${1//-/_}
    local what=$(sed -n '1s/^(\* \(.*\)\. Here Coq.*/\1/p' "build/Won_$f.v")          # its first line says what it proves
    coq build/Moves_$f.v && coq build/Won_$f.v && echo "$what: checked by Coq in $((SECONDS - t)) s" || { echo "$1: FAILED"; exit 255; }
}
export -f coq one
all() { (cd moves && ls -S $1-*.xz | sed 's/\.xz$//'); }                                 # the longest first
case "$*" in
    "") lists=$(all f5); last=Main.v ;;
    centre) lists=$(all f6); last=Centre.v ;;
    *) lists=$*; last= ;;
esac
for f in Game Value Examples Bits Symmetry Checker Position; do echo "$f.v"; coq $f.v; done
python3 moves.py unpack $lists
printf '%s\n' $lists | xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one {}'
if [ -n "$last" ]; then echo "$last"; coq $last; fi

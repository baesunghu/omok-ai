#!/bin/bash
# Builds the prover, the checker and the training tools with g++ or clang++.
# Usage: ./build.sh [board size]          default 11, results go to build/
set -e
cd "$(dirname "$0")"
n=${1:-11}; cxx=${CXX:-g++}; flags="-std=c++20 -O3 -march=native -Wall -Wextra -DBN=$n -pthread"
mkdir -p build
$cxx $flags -o build/prove$n src/prove.cpp &
$cxx $flags -o build/batch$n src/batch.cpp &
$cxx $flags -o build/lessons$n src/lessons.cpp &
$cxx $flags -ffast-math -o build/train$n src/train.cpp &
$cxx $flags -ffast-math -o build/train_guide$n src/train_guide.cpp &
$cxx $flags -o build/test_core$n tests/test_core.cpp &
$cxx $flags -o build/check src/check.cpp &
for j in $(jobs -p); do wait $j; done
echo "built build/prove$n, build/check"

#!/bin/bash
# Compiles the player to WebAssembly. Needs clang with the wasm32-wasi C++ library, on Ubuntu 24.04:
#   apt install clang-18 lld-18 wasi-libc libc++-18-dev-wasm32 libc++abi-18-dev-wasm32 libclang-rt-18-dev-wasm32
set -e
cd "$(dirname "$0")"
n=${1:-11}; mkdir -p ../build
${CLANG:-clang++-18} --target=wasm32-wasi -std=c++20 -O3 -msimd128 -fno-exceptions -fno-rtti -mexec-model=reactor -DBN=$n \
    -Wall -Wextra -Wl,--strip-all -o ../build/player$n.wasm player.cpp
ls -l ../build/player$n.wasm

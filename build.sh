#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work="$(python3 -B workdir.py)"
export YUAN_WORKDIR="$work" TMPDIR="$work" TEMP="$work" TMP="$work"
flags=(-O3 -std=c++20 -ffast-math -pthread -static -fno-math-errno -Wall -Wextra)
build(){
    local name=$1
    shift
    g++ "${flags[@]}" "$@" yuan.cpp -o "$name.new"
    mv "$name.new" "$name"
}
case "${1:-n2}" in
 tablet) build yuan-arm -march=armv8.6-a+fp16+dotprod+i8mm ;;
 n2) build yuan-n2 -mcpu=neoverse-n2 -msve-vector-bits=128 -DN2 ;;
 hybrid) build yuan-hybrid -mcpu=neoverse-n2 -msve-vector-bits=128 -DN2 -DASIMD_MM ;;
 *) exit 1 ;;
esac

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
work="$(python3 -B workdir.py)"
export YUAN_WORKDIR="$work" TMPDIR="$work" TMP="$work" TEMP="$work"
printf 'Work directory: %s\n' "$work" >&2
case "${1:-tune}" in
    check|tune|serve|api-bench|api-test)
        if [[ -f SHA256SUMS ]]; then sha256sum --check --quiet SHA256SUMS; fi ;;
    encode) ;;
    topology) ;;
    *) echo "Usage: bash n2.sh [serve|topology|api-bench|api-test|tune|check|encode] [--help]" >&2; exit 2;;
esac
if [[ $# -eq 0 ]]; then set -- tune; fi
case "$1" in
    serve) shift; exec python3 -u gateway.py "$@" ;;
    topology) shift; exec python3 -u gateway.py --inspect "$@" ;;
    api-bench|api-test) exec python3 -u api_check.py "$@" ;;
    *) exec python3 -u bench.py "$@" ;;
esac

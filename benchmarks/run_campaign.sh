#!/usr/bin/env bash
# Full Raspberry Pi campaign behind the paper's evaluation section.
#
#   benchmarks/run_campaign.sh <venv-with-gmpy2> <venv-without-gmpy2> <out-dir>
#
# The two virtual environments differ only in whether gmpy2 is installed.
# Stages run most-important-first; each appends raw CSV rows to <out-dir>.
# The whole campaign takes a little over an hour on a Raspberry Pi 4B.
set -u
FAST=${1:?venv with gmpy2}
PURE=${2:?venv without gmpy2}
OUT=${3:?output directory}
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/bench.py"
ALL="secp256r1 secp384r1 secp521r1 Ed25519 Ed448"
TWO="secp256r1 Ed25519"
mkdir -p "$OUT"
stage() { echo "=== $(date -Is) $*"; }

stage curves_fast
"$FAST/bin/python" "$B" run --out "$OUT" --campaign curves_fast --curves $ALL \
    --bounds 100000 --reps 7
stage curves_pure
"$PURE/bin/python" "$B" run --out "$OUT" --campaign curves_pure --curves $ALL \
    --bounds 100000 --reps 7
stage primitives
"$FAST/bin/python" "$B" primitives --out "$OUT" --campaign primitives_fast --curves $ALL --reps 7
"$PURE/bin/python" "$B" primitives --out "$OUT" --campaign primitives_pure --curves $ALL --reps 7
stage signed_bsgs
"$FAST/bin/python" "$B" signed-bsgs --out "$OUT" --campaign signed_bsgs --curves $TWO \
    --bounds 10000 1000000 100000000 --reps 5 --samples 30
stage tables
"$FAST/bin/python" "$B" tables --out "$OUT" --campaign tables --curves $TWO \
    --bounds 100000 1000000 --reps 5
stage cache
"$FAST/bin/python" "$B" cache --out "$OUT" --campaign cache --curves $TWO \
    --bounds 100000 1000000 --reps 7
stage scaling
"$FAST/bin/python" "$B" run --out "$OUT" --campaign scaling --curves $TWO --ops-iters 0 \
    --strategies table --bounds 1000 10000 1000000 --reps 7
"$FAST/bin/python" "$B" run --out "$OUT" --campaign scaling --curves $TWO --ops-iters 0 \
    --strategies bsgs --bounds 1000 10000 1000000 10000000 100000000 1000000000 10000000000 --reps 7
stage scaling_large
"$FAST/bin/python" "$B" run --out "$OUT" --campaign scaling --curves $TWO --ops-iters 0 \
    --strategies table --bounds 10000000 --reps 3
"$FAST/bin/python" "$B" run --out "$OUT" --campaign scaling --curves $TWO --ops-iters 0 \
    --strategies bsgs --bounds 1000000000000 --reps 3 --decrypt-samples 15 --small-samples 5 \
    --boundary-repeats 1
"$FAST/bin/python" "$B" cache --out "$OUT" --campaign cache --curves secp256r1 \
    --bounds 10000000 --reps 3
stage done

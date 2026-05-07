#!/usr/bin/env bash
# Quick smoke-test of the gpuhash bench variants after the
# multi-hasher-gpu branch lands. Pull the branch, run this script.
#
#   git checkout feat/multi-hasher-gpu
#   ./scripts/gpu_hash_smoke.sh
#
# Writes each run's markdown output to /tmp so the results survive
# after the second run scrolls the first off the terminal.

set -e
cd "$(dirname "$0")/.."

BLAKE3_OUT=/tmp/gpuhash_blake3.md
KECCAK_OUT=/tmp/gpuhash_keccak.md

echo "running blake3 suite → $BLAKE3_OUT"
./run_benchmarks.sh --hasher blake3 --output "$BLAKE3_OUT" bolt bolt-metal bolt-gpuhash-sync bolt-gpuhash-pipelined

echo
echo "running keccak256 suite → $KECCAK_OUT"
./run_benchmarks.sh --hasher keccak256 --output "$KECCAK_OUT" bolt bolt-gpuhash-pipelined

echo
echo "=== results files ==="
echo "  blake3:    $BLAKE3_OUT"
echo "  keccak256: $KECCAK_OUT"
echo
echo "view:  cat $BLAKE3_OUT $KECCAK_OUT"

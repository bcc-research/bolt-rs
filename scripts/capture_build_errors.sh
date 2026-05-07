#!/usr/bin/env bash
# Capture the full cargo build output for the metal_gpu feature so we
# can diagnose compile errors that scroll off the terminal.
#
#   ./scripts/capture_build_errors.sh
#
# Writes the build log to /tmp/bolt_build.err, then prints the first
# 200 lines of the error lines so you can copy-paste them.

set +e
cd "$(dirname "$0")/.."

LOG=/tmp/bolt_build.err
echo "building with --features benchmark,metal_gpu (log: $LOG)" >&2
cargo build --release --bin quick_bench --features benchmark,metal_gpu > "$LOG" 2>&1
status=$?

echo
echo "=== first 200 lines containing 'error' / 'warning' ==="
grep -nE 'error|warning|-->' "$LOG" | head -200

echo
echo "=== full log tail (last 100 lines) ==="
tail -100 "$LOG"

echo
echo "cargo exit status: $status"
echo "full log at: $LOG"

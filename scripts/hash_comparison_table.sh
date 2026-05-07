#!/usr/bin/env bash
# Run each scheme in SYSTEMS with each hasher in HASHERS, then emit a
# markdown cross-table with hashers as columns and schemes as rows,
# totals as cells.
#
# Usage:
#   ./scripts/hash_comparison_table.sh
#
# Override the sets:
#   HASHERS="sha256 blake3" SYSTEMS="bolt bolt-metal" ./scripts/hash_comparison_table.sh
#
# Output:
#   * Per-(hasher, scheme) markdown under /tmp/bench_<hasher>_<scheme>.md
#   * Final cross-table printed to stdout and saved to /tmp/hash_table.md

set -e
cd "$(dirname "$0")/.."

HASHERS="${HASHERS:-sha256 keccak256 blake2s blake3}"
# Default set: three representative schemes (bolt-xor, bolt-preprocess,
# bolt32 d=16) × five variants (CPU, metal sync, metal pipelined,
# gpuhash sync, gpuhash pipelined) = 15 rows. Grouped so the table
# reads naturally scheme-by-scheme.
SYSTEMS="${SYSTEMS:-
    bolt-xor
    bolt-xor-metal
    bolt-xor-metal-pipelined
    bolt-xor-gpuhash-sync
    bolt-xor-gpuhash-pipelined
    bolt-preprocess
    bolt-preprocess-metal
    bolt-preprocess-metal-pipelined
    bolt-preprocess-gpuhash-sync
    bolt-preprocess-gpuhash-pipelined
    bolt32
    bolt32-metal
    bolt32-metal-pipelined
    bolt32-gpuhash-sync
    bolt32-gpuhash-pipelined
}"

echo "hashers: $HASHERS"
echo "systems: $SYSTEMS"
echo

# Collect results into a flat file of "scheme|hasher|total" lines so
# shell doesn't need assoc arrays (they're bash >=4.0 only).
RESULTS=/tmp/hash_table_results.txt
: > "$RESULTS"

for hasher in $HASHERS; do
    for scheme in $SYSTEMS; do
        out=/tmp/bench_${hasher}_${scheme//[^a-zA-Z0-9_]/_}.md
        echo "=== $hasher / $scheme → $out ==="
        if ./run_benchmarks.sh --hasher "$hasher" --output "$out" "$scheme" 2>&1 | tail -3; then
            # Pull the last "Total Commit Time" column in the Summary
            # Comparison section. Matches rows of the form
            #   | <scheme label> | <shape> | <total> |
            # We take the last one that matches anything (benches that
            # emit a breakdown line append to the summary).
            total=$(grep -E '^\|' "$out" \
                    | grep -vE '^\| *(Scheme|----|-)' \
                    | awk -F'|' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $(NF-1)); print $(NF-1)}' \
                    | grep -vE '^(Total Commit Time|-+)$' \
                    | grep -v '^$' \
                    | tail -1)
            if [[ -z "$total" ]]; then total="N/A"; fi
        else
            total="FAIL"
        fi
        echo "  → $total"
        echo "${scheme}|${hasher}|${total}" >> "$RESULTS"
    done
done

echo
echo "=== Cross-table ==="

TABLE_OUT=/tmp/hash_table.md
{
    # Header row
    printf "| Scheme"
    for hasher in $HASHERS; do printf " | %s" "$hasher"; done
    printf " |\n"
    # Separator
    printf "|--------"
    for _ in $HASHERS; do printf "|--------"; done
    printf "|\n"
    # Body
    for scheme in $SYSTEMS; do
        printf "| %s" "$scheme"
        for hasher in $HASHERS; do
            cell=$(grep "^${scheme}|${hasher}|" "$RESULTS" | cut -d'|' -f3)
            if [[ -z "$cell" ]]; then cell="—"; fi
            printf " | %s" "$cell"
        done
        printf " |\n"
    done
} | tee "$TABLE_OUT"

# Concatenate every per-(hasher, scheme) markdown into ONE combined file
# so downstream tooling (`scripts/analyze_layout.py`) only needs a
# single artifact per machine. Each original file already starts with a
# `# Benchmark Results` header and has its own `Active hasher` +
# `## Machine` block — analyze_layout.py splits on those headers when
# it sees the combined file, so no further demarcation is needed.
COMBINED_OUT=/tmp/hash_table_combined.md
: > "$COMBINED_OUT"
for hasher in $HASHERS; do
    for scheme in $SYSTEMS; do
        out=/tmp/bench_${hasher}_${scheme//[^a-zA-Z0-9_]/_}.md
        if [[ -f "$out" ]]; then
            cat "$out" >> "$COMBINED_OUT"
            printf "\n\n" >> "$COMBINED_OUT"
        fi
    done
done

echo
echo "Saved: $TABLE_OUT     (cross-table only)"
echo "Saved: $COMBINED_OUT  (all per-bench markdowns stitched together)"
echo
echo "To analyze:"
echo "  ./scripts/analyze_layout.py $COMBINED_OUT"
echo
echo "To cross-compare machines, collect $COMBINED_OUT from each machine"
echo "and pass them all to analyze_layout.py:"
echo "  ./scripts/analyze_layout.py /path/to/m1_combined.md /path/to/m4_combined.md"

#!/usr/bin/env bash
# Sweep BOLT_CONSTRAINTS_PER_GROUP for a Metal expander bench and
# print the expander stage time for each value. Lets us find the
# sweet spot for the bolt32-metal / bolt-preprocess-metal / etc
# expander dispatches.
#
# Usage:
#   ./scripts/cpg_sweep.sh                        # default: bolt32-metal with blake3
#   SCHEME=bolt-preprocess-metal ./scripts/cpg_sweep.sh
#   HASHER=keccak256 CPG_VALUES="1 2 4 8 16 32 64" ./scripts/cpg_sweep.sh

set -e
cd "$(dirname "$0")/.."

SCHEME="${SCHEME:-bolt32-metal}"
HASHER="${HASHER:-blake3}"
CPG_VALUES="${CPG_VALUES:-1 2 4 8 16 32}"

echo "sweeping BOLT_CONSTRAINTS_PER_GROUP ∈ {$CPG_VALUES}"
echo "scheme:  $SCHEME"
echo "hasher:  $HASHER"
echo

printf "%-6s  %-12s  %-12s  %-12s  %s\n" cpg expander rs merkle e2e
printf "%-6s  %-12s  %-12s  %-12s  %s\n" ------ ------------ ------------ ------------ ------------

for cpg in $CPG_VALUES; do
    out=/tmp/cpg_${cpg}_${SCHEME}.log
    BOLT_CONSTRAINTS_PER_GROUP="$cpg" \
        ./run_benchmarks.sh --hasher "$HASHER" --output /tmp/cpg_${cpg}.md "$SCHEME" \
        > "$out" 2>&1

    # Pull the e2e_... tag line from stderr and parse its fields.
    line=$(grep -oE '\[e2e_[a-zA-Z0-9_]+ d=[0-9]+ m=2\^[0-9]+ n=2\^[0-9]+[^]]*\][^$]*' "$out" | tail -1)
    if [[ -z "$line" ]]; then
        # Fallback: scheme may not emit e2e_ tag (raa / rs / brakedown).
        line=$(grep -E 'total: ' "$out" | tail -1)
    fi

    expander=$(echo "$line" | grep -oE 'expander: [^ ]+' | head -1 | awk '{print $2}')
    rs=$(echo "$line" | grep -oE 'rs: [^ ]+' | head -1 | awk '{print $2}')
    merkle=$(echo "$line" | grep -oE 'merkle: [^ ]+' | head -1 | awk '{print $2}')
    e2e=$(echo "$line" | grep -oE '(e2e|total): [^ ]+' | head -1 | awk '{print $2}')

    printf "%-6s  %-12s  %-12s  %-12s  %s\n" \
        "$cpg" "${expander:-—}" "${rs:-—}" "${merkle:-—}" "${e2e:-—}"
done

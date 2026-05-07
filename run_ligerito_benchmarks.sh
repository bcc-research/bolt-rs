#!/usr/bin/env bash
set -euo pipefail

# Run all Ligerito benchmarks (CPU variants only — GPU-hash requires macOS + Metal).
# Usage: ./run_ligerito_benchmarks.sh [--repeat N] [--include-128-30]

SYSTEMS=(
    ligerito-20 ligerito-23 ligerito-25 ligerito-30
    ligerito-128-20 ligerito-128-23 ligerito-128-24 ligerito-128-25
    sumcheck-32-23 sumcheck-32-24 sumcheck-32-25 sumcheck-32-26 sumcheck-32-27
    sumcheck-128-23 sumcheck-128-24 sumcheck-128-25 sumcheck-128-26 sumcheck-128-27
)

REPEAT=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --include-128-30) SYSTEMS+=(ligerito-128-30); shift ;;
        --repeat) REPEAT="$2"; shift 2 ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

echo "=== Ligerito benchmarks (repeat=$REPEAT) ==="
echo "Systems: ${SYSTEMS[*]}"
echo ""

# Run benchmarks, capture all output for parsing.
TMPLOG=$(mktemp)
trap 'rm -f "$TMPLOG"' EXIT

export LIGERITO_TIMING=1
for i in $(seq 1 "$REPEAT"); do
    if [[ $REPEAT -gt 1 ]]; then
        echo "--- Run $i/$REPEAT ---"
    fi
    cargo run --release --bin quick_bench -- --no-isolation "${SYSTEMS[@]}" 2>&1 | tee -a "$TMPLOG"
done

# Parse into summary table.
python3 - "$TMPLOG" "$REPEAT" <<'PYEOF'
import sys, re
from collections import defaultdict

def parse_duration(s):
    """Parse Rust Duration format like '1.23s', '456.78ms', '12.34µs'"""
    s = s.strip()
    if s.endswith('ms'):
        return float(s[:-2]) / 1000.0
    elif s.endswith('µs') or s.endswith('us'):
        return float(s[:-2]) / 1_000_000.0
    elif s.endswith('s'):
        return float(s[:-1])
    return 0.0

def fmt_duration(secs):
    if secs >= 1.0:
        return f"{secs:.2f}s"
    elif secs >= 0.001:
        return f"{secs*1000:.2f}ms"
    else:
        return f"{secs*1_000_000:.2f}µs"

def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0: return 0.0
    if n % 2 == 1: return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0

lines = open(sys.argv[1]).read().splitlines()
repeat = int(sys.argv[2])

all_runs = defaultdict(list)
cur = None

for line in lines:
    m = re.match(r'\s*\[ligerito-?(128-)?(\d+)\] allocating 2\^(\d+) poly \((.+?)\)', line)
    if m:
        field_tag = m.group(1) or ''
        label = f"ligerito-{field_tag}{m.group(2)}"
        cur = {'label': label, 'log_n': m.group(3), 'fields': m.group(4), 'steps': []}
        continue

    # Sumcheck standalone (before cur check — sumcheck lines have no preceding allocating line)
    m = re.match(r'\[sumcheck (\d+) n=2\^(\d+)\] (.+)', line)
    if m:
        key = f"sumcheck-{m.group(1)}-{m.group(2)}"
        all_runs.setdefault(key, []).append({
            'label': key, 'log_n': m.group(2), 'fields': f"GF(2^{m.group(1)})",
            'steps': [], 'total': m.group(3).strip(), 'secs': parse_duration(m.group(3).strip()),
            'is_sumcheck': True, 'sc_field': m.group(1), 'sc_log_n': m.group(2),
        })
        continue

    if cur is None:
        continue

    m = re.match(r'\s*\[timing\] (.+?):\s+(.+)', line)
    if m:
        if cur is not None:
            cur['steps'].append((m.group(1).strip(), m.group(2).strip()))
        continue

    m = re.match(r'\s*\[commit\] (.+?):\s+(.+)', line)
    if m:
        cur['steps'].append((f"  {m.group(1).strip()}", m.group(2).strip()))
        continue

    m = re.match(r'\s*\[proof\] (.+)', line)
    if m:
        cur.setdefault('proof_lines', []).append(m.group(1).strip())
        continue

    m = re.match(r'\[ligerito\w* n=2\^\d+.*?\] prover: (.+?)\s+proof: (.+?) KB', line)
    if m:
        cur['total'] = m.group(1).strip()
        cur['proof_kb'] = m.group(2).strip()
        # Parse duration to seconds for median computation
        dur_str = cur['total']
        secs = parse_duration(dur_str)
        cur['secs'] = secs
        all_runs[cur['label']].append(cur)
        cur = None

# For each config, pick the median run (or last run for breakdown display)
configs_median = {}
for label, runs in all_runs.items():
    secs_list = [r['secs'] for r in runs]
    med = median(secs_list)
    # Pick the run closest to median for display
    best_idx = min(range(len(runs)), key=lambda i: abs(runs[i]['secs'] - med))
    entry = dict(runs[best_idx])
    if repeat > 1:
        entry['total'] = fmt_duration(med)
        entry['secs'] = med
        entry['all_secs'] = secs_list
    configs_median[label] = entry

if not configs_median:
    print("\nNo ligerito results found.")
    sys.exit(0)

# Print in a stable order
order = [
    'ligerito-20', 'ligerito-23', 'ligerito-25', 'ligerito-30',
    'ligerito-128-20', 'ligerito-128-23', 'ligerito-128-24', 'ligerito-128-25', 'ligerito-128-30',
]
ordered = [configs_median[k] for k in order if k in configs_median]

print("\n" + "=" * 72)
print(f"LIGERITO BENCHMARK SUMMARY {'(median of ' + str(repeat) + ')' if repeat > 1 else ''}")
print("=" * 72)

# --- CPU-only summary table ---
print(f"\n### CPU-only summary\n")
print(f"{'Config':<35} | {'Prover':>10} | {'Proof KB':>10}")
print(f"{'-'*35}-+-{'-'*10}-+-{'-'*10}")
for c in ordered:
    label = f"{c['label']} ({c['fields']})"
    print(f"{label:<35} | {c.get('total','?'):>10} | {c.get('proof_kb','?'):>10}")
if repeat > 1:
    print(f"\n  (each value is median of {repeat} runs)")

# --- Proof system × size matrix ---
print(f"\n### Prover time by size\n")
sizes = ['20', '23', '24', '25', '30']
systems = [
    ('Ligerito T=32,U=128', 'ligerito-{}'),
    ('Ligerito T=U=128',    'ligerito-128-{}'),
]
# Header
hdr = f"{'System':<22}"
for s in sizes:
    hdr += f" | {'2^'+s:>8}"
print(hdr)
print(f"{'-'*22}" + "".join(f"-+-{'-'*8}" for _ in sizes))
for sys_name, pattern in systems:
    row = f"{sys_name:<22}"
    vals = []
    for s in sizes:
        key = pattern.format(s)
        if key in configs_median:
            vals.append((s, configs_median[key].get('total', '—')))
        else:
            vals.append((s, '—'))
    # Find best (min time)
    best_secs = float('inf')
    best_size = None
    for s in sizes:
        key = pattern.format(s)
        if key in configs_median and configs_median[key]['secs'] > 0:
            if configs_median[key]['secs'] < best_secs:
                best_secs = configs_median[key]['secs']
                best_size = s
    for s, v in vals:
        marker = ' *' if s == best_size and best_size else ''
        row += f" | {v+marker:>8}"
    print(row)
print(f"\n  * = fastest variant")

# --- Proof size by size matrix ---
print(f"\n### Proof size by size\n")
hdr = f"{'System':<22}"
for s in sizes:
    hdr += f" | {'2^'+s:>10}"
print(hdr)
print(f"{'-'*22}" + "".join(f"-+-{'-'*10}" for _ in sizes))
for sys_name, pattern in systems:
    row = f"{sys_name:<22}"
    for s in sizes:
        key = pattern.format(s)
        if key in configs_median:
            kb = configs_median[key].get('proof_kb', '—')
            row += f" | {kb+' KB':>10}"
        else:
            row += f" | {'—':>10}"
    print(row)

# --- Sumcheck table ---
sc_entries = {}  # (field, log_n) -> [secs]
for label, runs in all_runs.items():
    if runs and runs[0].get('is_sumcheck'):
        f = runs[0]['sc_field']
        n = runs[0]['sc_log_n']
        sc_entries.setdefault((f, n), []).extend([r['secs'] for r in runs])

if sc_entries:
    sc_sizes = sorted(set(n for (_, n) in sc_entries))
    sc_fields = sorted(set(f for (f, _) in sc_entries))
    print(f"\n### Sumcheck (standalone)\n")
    hdr = f"{'Field':<15}"
    for sz in sc_sizes:
        hdr += f" | {'2^'+sz:>8}"
    print(hdr)
    print(f"{'-'*15}" + "".join(f"-+-{'-'*8}" for _ in sc_sizes))
    for f in sc_fields:
        row = f"{'GF(2^'+f+')':<15}"
        for sz in sc_sizes:
            secs = sc_entries.get((f, sz), [])
            if secs:
                med = median(secs)
                row += f" | {fmt_duration(med):>8}"
            else:
                row += f" | {'—':>8}"
        print(row)

# --- Per-config step breakdown ---
print(f"\n{'='*72}")
print("STEP BREAKDOWN")
print("=" * 72)

for c in ordered:
    total = c.get('total', '?')
    proof = c.get('proof_kb', '?')
    print(f"\n{c['label']}  ({c['fields']})")
    if repeat > 1 and 'all_secs' in c:
        runs_str = ', '.join(fmt_duration(s) for s in sorted(c['all_secs']))
        print(f"  All runs: [{runs_str}]  → median: {total}")
    else:
        print(f"  Total: {total}   Proof: {proof} KB")
    steps = c.get('steps', [])
    if steps:
        print(f"  {'Step':<50} {'Time':>12}")
        print(f"  {'-'*50} {'-'*12}")
        for name, t in steps:
            print(f"  {name:<50} {t:>12}")
    proof_lines = c.get('proof_lines', [])
    if proof_lines:
        print(f"  Proof breakdown:")
        for pl in proof_lines:
            print(f"    {pl}")

print()
PYEOF

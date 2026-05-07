#!/usr/bin/env bash
set -euo pipefail

# Collect benchmarks for Bolt, RAA, Interleaved RS, and Brakedown.
# Bolt/RAA/RS/Brakedown commit 2^30 field elements; Ligerito configs vary (2^20-2^30).
#
# Usage: ./run_benchmarks.sh [OPTIONS] [SYSTEM...]
#
# Systems: bolt, bolt-metal, raa, raa-small, rs, brakedown
#   (no system args = run all)
#
# Options:
#   --metal               Run only Metal GPU sync benchmarks (macOS only)
#   --pipelined           Run only within-commit pipelined benchmarks
#   --gpu-hash            Run only CPU-encode + GPU-hash sync benchmarks
#   --gpu-hash-pipelined  Run only CPU-encode ‖ GPU-hash pipelined benchmarks
#   --all                 Run everything (all five categories above)
#   --quick               Single run per benchmark (bypasses criterion)
#   --output F            Write markdown to file F (default: stdout)
#   --hasher NAME         sha256 (default) | blake3 | blake2s | blake2b | keccak256

FEATURES="benchmark"
OUTPUT=""
QUICK=""
METAL=""        # runtime flag to forward to quick_bench
PIPELINED=""
GPU_HASH=""
GPU_HASH_PIPELINED=""
ALL=""
HASHER=""       # forwarded to quick_bench as --hasher <name>
REPEAT=1
SYSTEMS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --metal) METAL=1; FEATURES="benchmark,metal_gpu"; shift ;;
        --pipelined) PIPELINED=1; shift ;;
        --gpu-hash) GPU_HASH=1; FEATURES="benchmark,metal_gpu"; shift ;;
        --gpu-hash-pipelined) GPU_HASH_PIPELINED=1; FEATURES="benchmark,metal_gpu"; shift ;;
        --all) ALL=1; FEATURES="benchmark,metal_gpu"; shift ;;
        --quick) QUICK=1; shift ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --hasher) HASHER="$2"; shift 2 ;;
        --repeat) REPEAT="$2"; shift 2 ;;
        --paper)
            SYSTEMS=(bolt-xor bolt32 raa ligerito-30 brakedown)
            ALL=1; FEATURES="benchmark,metal_gpu"
            shift ;;
        --list)
            echo "Available systems:"
            echo "  bolt            Bolt sketch code (expander + RS + Merkle) — CPU, 2^7 rows x 2^23 msg cols"
            echo "  bolt32          Bolt with 32-bit coeffs, degree 16 (e2e)"
            echo "  bolt32-d8       Bolt with 32-bit coeffs, degree 8 (e2e)"
            echo "  bolt32-d12      Bolt with 32-bit coeffs, degree 12 (e2e)"
            echo "  bolt-iso        Bolt with GF(2^8)-linear encoding (Conway expander + iso + BinaryElem32 RS)"
            echo "  bolt-preprocess Bolt with preprocessed GF(2^8) expander (all-BinaryElem32 pipeline)"
            echo "  bolt-xor        Bolt with GF(2) expander (XOR-only accumulation)"
            echo "  bolt-metal      Bolt sketch code — Metal GPU (macOS, requires --metal)"
            echo "  bolt32-metal    Bolt32 — Metal GPU 32-bit CLMUL (macOS, requires --metal)"
            echo "  bolt32-d8-metal Bolt32 d=8 — Metal GPU (macOS, requires --metal)"
            echo "  bolt32-d12-metal Bolt32 d=12 — Metal GPU (macOS, requires --metal)"
            echo "  bolt-iso-metal  Bolt iso — Metal GPU Conway 8-bit (macOS, requires --metal)"
            echo "  bolt-preprocess-metal  Bolt preprocess — Metal GPU (macOS, requires --metal)"
            echo "  bolt-xor-metal  Bolt xor — Metal GPU XOR-only (macOS, requires --metal)"
            echo "  rs-metal        Interleaved RS — Metal GPU FFT (macOS, requires --metal)"
            echo "  raa-metal       RAA — Metal GPU (macOS, requires --metal)"
            echo "  brakedown-metal Brakedown — Metal GPU, optimal proof dims (macOS, requires --metal)"
            echo "  bolt-metal-pipelined       Bolt Metal pipelined (GPU encode ‖ CPU merkle, macOS, requires --metal)"
            echo "  bolt32-metal-pipelined     Bolt32 (d=16) Metal pipelined"
            echo "  bolt32-d8-metal-pipelined  Bolt32 d=8 Metal pipelined"
            echo "  bolt32-d12-metal-pipelined Bolt32 d=12 Metal pipelined"
            echo "  bolt-xor-metal-pipelined   Bolt XOR Metal pipelined"
            echo "  bolt-iso-metal-pipelined   Bolt iso Metal pipelined"
            echo "  bolt-preprocess-metal-pipelined  Bolt preprocess Metal pipelined"
            echo "  brakedown-metal-pipelined  Brakedown Metal pipelined"
            echo "  raa             RAA encode + Merkle, 2^7 rows x 2^23 msg cols, q=4 (needs ~16-33 GiB)"
            echo "  raa-small       RAA encode + Merkle, 2^7 rows x 2^22 msg cols, q=4"
            echo "  rs              Interleaved Reed-Solomon + Merkle, 2^7 rows x 2^23 msg cols (rate 1/2)"
            echo "  brakedown       Brakedown encode + Merkle, optimal proof dims (d=0.02: 2^9x2^21, d=0.07: 2^10x2^20)"
            echo "  bolt-gpuhash-sync       Bolt CPU encode + GPU hash sync (requires --gpu-hash)"
            echo "  bolt-gpuhash-pipelined  Bolt CPU encode ‖ GPU hash (requires --gpu-hash-pipelined)"
            exit 0 ;;
        --help|-h)
            head -15 "$0" | tail -12
            echo
            echo "Use --list to see available systems."
            exit 0 ;;
        --*) echo "Unknown option: $1"; exit 1 ;;
        *) SYSTEMS+=("$1"); shift ;;
    esac
done

STDERR_LOG=$(mktemp)
trap 'rm -f "$STDERR_LOG"' EXIT

# Auto-enable metal_gpu feature if the user named any bench whose dispatch
# is `#[cfg(feature = "metal_gpu")]` — i.e. anything containing "metal" or
# "gpuhash". Otherwise the bench function is compiled out and the run
# silently does nothing for that name. This is a common footgun when
# invoking specific benches by name without --metal/--gpu-hash flags.
for s in "${SYSTEMS[@]+"${SYSTEMS[@]}"}"; do
    if [[ "$s" == *metal* || "$s" == *gpuhash* ]]; then
        if [[ "$FEATURES" != *"metal_gpu"* ]]; then
            echo "note: '$s' requires metal_gpu — enabling feature" >&2
            FEATURES="benchmark,metal_gpu"
        fi
        break
    fi
done

# Always use the quick_bench path. The legacy criterion path has been
# removed — its filter list never covered the new variants (bolt-direct,
# *-metal-pipelined, etc.) and the per-iteration cost on 10s+ benches
# wasn't buying meaningful statistical signal anyway.
if [[ -n "$QUICK" ]]; then : ; fi  # accept --quick for backwards compat (no-op)

# All pipelined bench functions are gated on `cfg(feature = "metal_gpu")`,
# so --pipelined needs the metal_gpu feature compiled in. Without it the
# bench dispatch lines disappear at compile time and the subprocess
# spawned per bench would do nothing — silently producing an empty Summary.
if [[ -n "$PIPELINED" && "$FEATURES" != *"metal_gpu"* ]]; then
    echo "note: --pipelined requires Metal — enabling metal_gpu feature" >&2
    FEATURES="benchmark,metal_gpu"
fi

echo "Building quick_bench..." >&2
cargo build --release --bin quick_bench --features "$FEATURES" 2>&1 | tail -1 >&2
QUICK_ARGS=""
# Forward only the runtime flags the user actually asked for. The build
# feature flag (metal_gpu) and the runtime flag (--metal) are now decoupled
# so --pipelined doesn't accidentally pull in MetalSync benches.
[[ -n "$METAL" ]] && QUICK_ARGS="$QUICK_ARGS --metal"
[[ -n "$PIPELINED" ]] && QUICK_ARGS="$QUICK_ARGS --pipelined"
[[ -n "$GPU_HASH" ]] && QUICK_ARGS="$QUICK_ARGS --gpu-hash"
[[ -n "$GPU_HASH_PIPELINED" ]] && QUICK_ARGS="$QUICK_ARGS --gpu-hash-pipelined"
[[ -n "$ALL" ]] && QUICK_ARGS="$QUICK_ARGS --all"
[[ -n "$HASHER" ]] && QUICK_ARGS="$QUICK_ARGS --hasher $HASHER"
# Pass system names through
for s in "${SYSTEMS[@]+"${SYSTEMS[@]}"}"; do
    QUICK_ARGS="$QUICK_ARGS $s"
done
echo "Running quick benchmarks (repeat=$REPEAT)..." >&2
# Tee stderr to both the log (for the python parser) and the terminal,
# so bench output appears live and panics aren't silently discarded.
export LIGERITO_TIMING=1
for _run_i in $(seq 1 "$REPEAT"); do
    if [[ $REPEAT -gt 1 ]]; then
        echo "--- Run $_run_i/$REPEAT ---" >&2
    fi
    set +e
    cargo run --release --bin quick_bench --features "$FEATURES" -- $QUICK_ARGS \
        2> >(tee -a "$STDERR_LOG" >&2)
    QUICK_EXIT=$?
    set -e
    if [[ $QUICK_EXIT -ne 0 ]]; then
        echo "" >&2
        echo "!! quick_bench exited with status $QUICK_EXIT — see output above" >&2
        exit $QUICK_EXIT
    fi
done

echo "Parsing results..." >&2

# Gather a machine fingerprint so the markdown output identifies which
# host produced it. Cross-machine comparison scripts key off this.
# Silent on failure — not all fields are guaranteed on every platform.
MACHINE_CHIP="unknown"
MACHINE_CORES="unknown"
MACHINE_OS="unknown"
if command -v sysctl >/dev/null 2>&1; then
    if v=$(sysctl -n machdep.cpu.brand_string 2>/dev/null); then MACHINE_CHIP="$v"; fi
    if v=$(sysctl -n hw.ncpu 2>/dev/null); then MACHINE_CORES="$v"; fi
fi
if command -v sw_vers >/dev/null 2>&1; then
    if v=$(sw_vers -productVersion 2>/dev/null); then MACHINE_OS="macOS $v"; fi
elif [[ -r /etc/os-release ]]; then
    MACHINE_OS=$(. /etc/os-release && echo "${PRETTY_NAME:-linux}")
fi
MACHINE_HOST="$(hostname 2>/dev/null || echo unknown)"

python3 - "$STDERR_LOG" "$OUTPUT" "${HASHER:-sha256}" \
    "$MACHINE_CHIP" "$MACHINE_CORES" "$MACHINE_OS" "$MACHINE_HOST" "$REPEAT" <<'PYEOF'
import sys, re
from collections import defaultdict

stderr_file, output_file, active_hasher = sys.argv[1], sys.argv[2], sys.argv[3]
machine_chip, machine_cores, machine_os, machine_host = sys.argv[4:8]
repeat_count = int(sys.argv[8]) if len(sys.argv) > 8 else 1

def parse_duration(s):
    s = s.strip()
    if s.endswith('ms'): return float(s[:-2]) / 1000.0
    if s.endswith('µs') or s.endswith('us'): return float(s[:-2]) / 1_000_000.0
    if s.endswith('s'): return float(s[:-1])
    return 0.0

def fmt_duration(secs):
    if secs >= 1.0: return f"{secs:.2f}s"
    if secs >= 0.001: return f"{secs*1000:.2f}ms"
    return f"{secs*1_000_000:.2f}µs"

def median_val(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0: return 0.0
    if n % 2 == 1: return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0

# Accumulate all timing values per system for median computation
cpu_system_times = defaultdict(list)  # system_key -> [seconds]
cpu_system_info = {}  # system_key -> last parsed entry dict

with open(stderr_file) as f:
    stderr_lines = [l.strip() for l in f if l.strip()]

# Parse step timings from eprintln
bolt_steps = []
bolt32_steps = []
bolt_iso_steps = []
bolt_direct_steps = []
bolt_preprocess_steps = []
bolt_xor_steps = []
bolt32_metal_steps = []
bolt_iso_metal_steps = []
bolt_preprocess_metal_steps = []
bolt_xor_metal_steps = []
rs_metal_steps = []
raa_metal_steps = []
brakedown_metal_steps = []
bolt_metal_pipelined_steps = []
raa_merkle_steps = []
rs_steps = []
brakedown_steps = []
ligerito_steps = []
ligerito_pending_breakdown = []
sumcheck_steps = []
# gpuhash (CPU encode + GPU hash) variants.
gpuhash_sync_steps = []
gpuhash_pipelined_steps = []

for line in stderr_lines:
    # gpuhash sync:  [label_gpuhash_sync shape=...] encode: X  gpu_hash: Y  build: Z  total: W
    m = re.match(r'\[(\S+)_gpuhash_sync(?: shape=([^\]]+))?\] encode: (.+?)\s+gpu_hash: (.+?)\s+build: (.+?)\s+total: (.+)', line)
    if m:
        gpuhash_sync_steps.append({
            'label': m.group(1),
            'shape': m.group(2) or '',
            'encode': m.group(3),
            'gpu_hash': m.group(4),
            'build': m.group(5),
            'total': m.group(6),
        })
        continue

    # gpuhash pipelined:  [label_gpuhash_pipelined shape=...] encode: X  msg_hash: Y  parity_hash: Z  build: W  total: T
    m = re.match(r'\[(\S+)_gpuhash_pipelined(?: shape=([^\]]+))?\] encode: (.+?)\s+msg_hash: (.+?)\s+parity_hash: (.+?)\s+build: (.+?)\s+total: (.+)', line)
    if m:
        gpuhash_pipelined_steps.append({
            'label': m.group(1),
            'shape': m.group(2) or '',
            'encode': m.group(3),
            'msg_hash': m.group(4),
            'parity_hash': m.group(5),
            'build': m.group(6),
            'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_(cpu|metal)_ip_exp8 d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_steps.append({
            'backend': m.group(1), 'degree': m.group(2), 'log_m': m.group(3), 'log_n': m.group(4),
            'expander': m.group(5), 'rs': m.group(6), 'merkle': m.group(7), 'total': m.group(8),
        })
        continue

    m = re.match(r'\[e2e_bolt32 d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt32_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_iso d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+iso\S+: (.+?)\s+rs: (.+?)\s+iso\S+: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_iso_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'iso_fwd': m.group(5), 'rs': m.group(6),
            'iso_back': m.group(7), 'merkle': m.group(8), 'total': m.group(9),
        })
        continue

    m = re.match(r'\[e2e_bolt_preprocess d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_preprocess_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_xor d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_xor_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_direct d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_direct_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt32_metal d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt32_metal_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_preprocess_metal d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_preprocess_metal_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_xor_metal d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+rs: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_xor_metal_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'rs': m.group(5), 'merkle': m.group(6), 'total': m.group(7),
        })
        continue

    m = re.match(r'\[e2e_bolt_iso_metal d=(\d+) m=2\^(\d+) n=2\^(\d+).*\] expander: (.+?)\s+iso\S+: (.+?)\s+rs: (.+?)\s+iso\S+: (.+?)\s+merkle: (.+?)\s+e2e: (.+)', line)
    if m:
        bolt_iso_metal_steps.append({
            'degree': m.group(1), 'log_m': m.group(2), 'log_n': m.group(3),
            'expander': m.group(4), 'iso_fwd': m.group(5), 'rs': m.group(6),
            'iso_back': m.group(7), 'merkle': m.group(8), 'total': m.group(9),
        })
        continue

    m = re.match(r'\[raa m=2\^(\d+) n=2\^(\d+) q=(\d+)\] encode: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        raa_merkle_steps.append({
            'log_m': m.group(1), 'log_n': m.group(2), 'q': m.group(3),
            'encode': m.group(4), 'merkle': m.group(5), 'total': m.group(6),
        })
        continue

    m = re.match(r'\[interleaved_rs msg=2\^(\d+) block=2\^(\d+) rows=(\d+)\] rs: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        rs_steps.append({
            'log_msg': m.group(1), 'log_block': m.group(2), 'rows': m.group(3),
            'rs': m.group(4), 'merkle': m.group(5), 'total': m.group(6),
        })
        continue

    m = re.match(r'\[interleaved_rs_metal msg=2\^(\d+) block=2\^(\d+) rows=(\d+)\] rs: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        rs_metal_steps.append({
            'log_msg': m.group(1), 'log_block': m.group(2), 'rows': m.group(3),
            'rs': m.group(4), 'merkle': m.group(5), 'total': m.group(6),
        })
        continue

    m = re.match(r'\[raa_metal m=2\^(\d+) n=2\^(\d+) q=(\d+)\] encode: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        raa_metal_steps.append({
            'log_m': m.group(1), 'log_n': m.group(2), 'q': m.group(3),
            'encode': m.group(4), 'merkle': m.group(5), 'total': m.group(6),
        })
        continue

    m = re.match(r'\[brakedown_metal n=2\^(\d+) m=2\^(\d+) (delta=\S+) (\S+) alpha=(\S+) rho=(\S+) c=(\d+) d=(\d+) n0=(\d+)\] encode: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        brakedown_metal_steps.append({
            'log_n': m.group(1), 'log_m': m.group(2),
            'delta': m.group(3), 'variant': m.group(4),
            'alpha': m.group(5), 'rho': m.group(6),
            'c': m.group(7), 'd': m.group(8), 'n0': m.group(9),
            'encode': m.group(10), 'merkle': m.group(11), 'total': m.group(12),
        })
        continue

    # Pipelined line — `shape=...]` is optional for backwards compat with
    # older outputs that didn't include dimensions.
    m = re.match(r'\[(\S*_pipelined\S*) commits=(\d+)(?: shape=([^\]]+))?\] sequential: (.+?) \((.+?)/commit\)\s+pipelined: (.+?) \((.+?)/commit\)\s+speedup: (.+?)x', line)
    if m:
        bolt_metal_pipelined_steps.append({
            'name': m.group(1),
            'commits': m.group(2),
            'shape': m.group(3) or '',
            'seq_total': m.group(4), 'seq_per': m.group(5),
            'pipe_total': m.group(6), 'pipe_per': m.group(7),
            'speedup': m.group(8),
        })
        continue

    m = re.match(r'\[brakedown n=2\^(\d+) m=2\^(\d+) (delta=\S+) (\S+) alpha=(\S+) rho=(\S+) c=(\d+) d=(\d+) n0=(\d+)\] encode: (.+?)\s+merkle: (.+?)\s+total: (.+)', line)
    if m:
        brakedown_steps.append({
            'log_n': m.group(1), 'log_m': m.group(2),
            'delta': m.group(3), 'variant': m.group(4),
            'alpha': m.group(5), 'rho': m.group(6),
            'c': m.group(7), 'd': m.group(8), 'n0': m.group(9),
            'encode': m.group(10), 'merkle': m.group(11), 'total': m.group(12),
        })
        continue

    # Sumcheck standalone
    m = re.match(r'\[sumcheck (\d+) n=2\^(\d+)\] (.+)', line)
    if m:
        sumcheck_steps.append({
            'field': m.group(1), 'log_n': m.group(2), 'time': m.group(3).strip(),
        })
        continue

    # Ligerito timing/commit/proof detail lines — accumulate into pending list
    m = re.match(r'\s*\[timing\]\s+(.+?):\s+(.+)', line)
    if m:
        ligerito_pending_breakdown.append((m.group(1).strip(), m.group(2).strip()))
        continue
    m = re.match(r'\s*\[commit\]\s+(.+?):\s+(.+)', line)
    if m:
        ligerito_pending_breakdown.append(('  ' + m.group(1).strip(), m.group(2).strip()))
        continue
    m = re.match(r'\s*\[proof\]\s+(.+)', line)
    if m and ligerito_steps:
        ligerito_steps[-1].setdefault('proof_breakdown', []).append(m.group(1).strip())
        continue

    # Ligerito recursive PCS (BinaryElem32)
    m = re.match(r'\[ligerito n=2\^(\d+) msg=2\^\d+.(\d+) steps=(\d+) q=(\d+)\] prover: (.+?)\s+proof: (.+?) KB\s+transcript: (\d+)', line)
    if m:
        ligerito_steps.append({
            'log_n': m.group(1), 'rows': m.group(2),
            'steps': m.group(3), 'queries': m.group(4),
            'prover': m.group(5), 'proof_kb': m.group(6),
            'transcript': m.group(7), 'field': '32',
            'breakdown': ligerito_pending_breakdown,
        })
        ligerito_pending_breakdown = []
        continue

    # Ligerito GPU-hash
    m = re.match(r'\[ligerito_gpuhash n=2\^(\d+) msg=2\^\d+.(\d+) steps=(\d+) q=(\d+)\] prover: (.+?)\s+proof: (.+?) KB\s+transcript: (\d+)', line)
    if m:
        ligerito_steps.append({
            'log_n': m.group(1), 'rows': m.group(2),
            'steps': m.group(3), 'queries': m.group(4),
            'prover': m.group(5), 'proof_kb': m.group(6),
            'transcript': m.group(7), 'field': '32', 'variant': 'gpuhash',
            'breakdown': ligerito_pending_breakdown,
        })
        ligerito_pending_breakdown = []
        continue

    # Ligerito 128-bit (BinaryElem128)
    m = re.match(r'\[ligerito128 n=2\^(\d+) msg=2\^\d+.(\d+) steps=(\d+) q=(\d+)\] prover: (.+?)\s+proof: (.+?) KB\s+transcript: (\d+)', line)
    if m:
        ligerito_steps.append({
            'log_n': m.group(1), 'rows': m.group(2),
            'steps': m.group(3), 'queries': m.group(4),
            'prover': m.group(5), 'proof_kb': m.group(6),
            'transcript': m.group(7), 'field': '128',
            'breakdown': ligerito_pending_breakdown,
        })
        ligerito_pending_breakdown = []
        continue

    # Ligerito 128-bit GPU-hash
    m = re.match(r'\[ligerito128_gpuhash n=2\^(\d+) msg=2\^\d+.(\d+) steps=(\d+) q=(\d+)\] prover: (.+?)\s+proof: (.+?) KB\s+transcript: (\d+)', line)
    if m:
        ligerito_steps.append({
            'log_n': m.group(1), 'rows': m.group(2),
            'steps': m.group(3), 'queries': m.group(4),
            'prover': m.group(5), 'proof_kb': m.group(6),
            'transcript': m.group(7), 'field': '128', 'variant': 'gpuhash',
            'breakdown': ligerito_pending_breakdown,
        })
        ligerito_pending_breakdown = []
        continue

    # Ligerito Metal encode
    m = re.match(r'\[ligerito_metal n=2\^(\d+) msg=2\^\d+.(\d+) steps=(\d+) q=(\d+)\] prover: (.+?)\s+proof: (.+?) KB\s+transcript: (\d+)', line)
    if m:
        ligerito_steps.append({
            'log_n': m.group(1), 'rows': m.group(2),
            'steps': m.group(3), 'queries': m.group(4),
            'prover': m.group(5), 'proof_kb': m.group(6),
            'transcript': m.group(7), 'field': '32', 'variant': 'metal',
            'breakdown': ligerito_pending_breakdown,
        })
        ligerito_pending_breakdown = []
        continue

import io
out = io.StringIO()  # main summary
dbg = io.StringIO()  # detailed breakdowns

machine_header = f"""# Benchmark Results

Bolt/RAA/RS/Brakedown commit 2^30 field elements; Ligerito configs vary (2^20–2^30).

**Active hasher**: `{active_hasher}`
_Re-run with_ `./run_benchmarks.sh --hasher NAME` _to compare families._

## Machine

- **Host**: `{machine_host}`
- **Chip**: {machine_chip}
- **Cores**: {machine_cores}
- **OS**: {machine_os}

"""
out.write(machine_header)
dbg.write(machine_header)

# Bolt
bolt_cpu = [b for b in bolt_steps if b['backend'] == 'cpu']
bolt_metal = [b for b in bolt_steps if b['backend'] == 'metal']

if bolt_cpu:
    dbg.write("## Bolt CPU (Sketch Code: Expander + RS + Merkle)\n\n")
    b = bolt_cpu[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (8-bit CLMUL) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_metal:
    dbg.write("## Bolt Metal GPU (Sketch Code: Expander + RS + Merkle)\n\n")
    b = bolt_metal[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Metal GPU) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

# Build a dict degree -> last entry (keeps the most recent run per degree).
bolt32_by_degree = {}
for b in bolt32_steps:
    bolt32_by_degree[b['degree']] = b
for degree in sorted(bolt32_by_degree.keys(), key=lambda x: int(x)):
    b = bolt32_by_degree[degree]
    dbg.write(f"## Bolt32 (32-bit Coefficients, Degree {b['degree']})\n\n")
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (32-bit CLMUL) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_iso_steps:
    dbg.write("## Bolt Iso (GF(2^8)-Linear, Conway Expander + BinaryElem32 RS)\n\n")
    b = bolt_iso_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Conway GF(2^8)) | {b['expander']} |\n")
    dbg.write(f"| Iso → BinaryElem32 | {b['iso_fwd']} |\n")
    dbg.write(f"| Reed-Solomon (BinaryElem32) | {b['rs']} |\n")
    dbg.write(f"| Iso ← Conway | {b['iso_back']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_preprocess_steps:
    dbg.write("## Bolt Preprocess (Preprocessed GF(2^8) Expander, All-BinaryElem32)\n\n")
    b = bolt_preprocess_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (32-bit CLMUL, GF(2^8) coeffs) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_direct_steps:
    dbg.write("## Bolt Direct (Conway Expander, Native Gf2p32Direct RS)\n\n")
    b = bolt_direct_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Conway) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_xor_steps:
    dbg.write("## Bolt XOR (GF(2) Expander, XOR-Only)\n\n")
    b = bolt_xor_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (XOR-only) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon | {b['rs']} |\n")
    dbg.write(f"| Merkle tree | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

# Metal GPU detail tables
bolt32_metal_by_degree = {}
for b in bolt32_metal_steps:
    bolt32_metal_by_degree[b['degree']] = b
for degree in sorted(bolt32_metal_by_degree.keys(), key=lambda x: int(x)):
    b = bolt32_metal_by_degree[degree]
    dbg.write(f"## Bolt32 — Metal GPU (32-bit CLMUL, Degree {degree})\n\n")
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Metal 32-bit CLMUL) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon (Metal FFT) | {b['rs']} |\n")
    dbg.write(f"| Merkle tree (CPU) | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_iso_metal_steps:
    dbg.write("## Bolt Iso — Metal GPU (Conway Expander + Metal FFT)\n\n")
    b = bolt_iso_metal_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Metal Conway GF(2^8)) | {b['expander']} |\n")
    dbg.write(f"| Iso → BinaryElem32 (Metal) | {b['iso_fwd']} |\n")
    dbg.write(f"| Reed-Solomon (Metal FFT) | {b['rs']} |\n")
    dbg.write(f"| Iso ← Conway (Metal) | {b['iso_back']} |\n")
    dbg.write(f"| Merkle tree (CPU) | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_preprocess_metal_steps:
    dbg.write("## Bolt Preprocess — Metal GPU (Preprocessed GF(2^8) → Metal)\n\n")
    b = bolt_preprocess_metal_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Metal 32-bit CLMUL, GF(2^8) coeffs) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon (Metal FFT) | {b['rs']} |\n")
    dbg.write(f"| Merkle tree (CPU) | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_xor_metal_steps:
    dbg.write("## Bolt XOR — Metal GPU (GF(2) Expander, XOR-Only)\n\n")
    b = bolt_xor_metal_steps[-1]
    dbg.write(f"Shape: m=2^{b['log_m']} columns, n=2^{b['log_n']} rows, d={b['degree']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Expander (Metal XOR-only) | {b['expander']} |\n")
    dbg.write(f"| Reed-Solomon (Metal FFT) | {b['rs']} |\n")
    dbg.write(f"| Merkle tree (CPU) | {b['merkle']} |\n")
    dbg.write(f"| **Total** | **{b['total']}** |\n")
    dbg.write("\n")

if bolt_metal_pipelined_steps:
    dbg.write("## Metal GPU — Pipelined Variants (GPU encode ‖ CPU merkle, within-commit)\n\n")
    dbg.write("For a single commit, the GPU encodes the parity columns while the CPU "
              "concurrently hashes the message columns (which are already valid input "
              "data, untouched by the GPU). After encode finishes, the CPU hashes the "
              "parity columns and assembles the merkle tree. `Seq` = strict "
              "encode-then-hash baseline, `Pipelined` = within-commit overlap.\n\n")
    dbg.write("| Variant | Seq (encode+hash) | Pipelined | Speedup |\n")
    dbg.write("|---------|-------------------|-----------|---------|\n")
    for p in bolt_metal_pipelined_steps:
        dbg.write(f"| {p['name']} | {p['seq_per']} | {p['pipe_per']} | **{p['speedup']}x** |\n")
    dbg.write("\n")

# RAA
if raa_merkle_steps:
    for r in raa_merkle_steps:
        dbg.write(f"## RAA (m=2^{r['log_m']}, n=2^{r['log_n']}, q={r['q']})\n\n")
        dbg.write("| Step | Time |\n")
        dbg.write("|------|------|\n")
        dbg.write(f"| Encode (repeat+permute+prefix_xor) | {r['encode']} |\n")
        dbg.write(f"| Merkle tree | {r['merkle']} |\n")
        dbg.write(f"| **Total** | **{r['total']}** |\n")
        dbg.write("\n")

if raa_metal_steps:
    for r in raa_metal_steps:
        dbg.write(f"## RAA — Metal GPU (m=2^{r['log_m']}, n=2^{r['log_n']}, q={r['q']})\n\n")
        dbg.write("| Step | Time |\n")
        dbg.write("|------|------|\n")
        dbg.write(f"| Encode (Metal RAA) | {r['encode']} |\n")
        dbg.write(f"| Merkle tree (CPU) | {r['merkle']} |\n")
        dbg.write(f"| **Total** | **{r['total']}** |\n")
        dbg.write("\n")

# Interleaved RS
if rs_steps:
    dbg.write("## Interleaved Reed-Solomon + Merkle\n\n")
    r = rs_steps[-1]
    dbg.write(f"Shape: msg=2^{r['log_msg']}, block=2^{r['log_block']}, rows={r['rows']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Reed-Solomon | {r['rs']} |\n")
    dbg.write(f"| Merkle tree | {r['merkle']} |\n")
    dbg.write(f"| **Total** | **{r['total']}** |\n")
    dbg.write("\n")

if rs_metal_steps:
    dbg.write("## Interleaved Reed-Solomon + Merkle — Metal GPU\n\n")
    r = rs_metal_steps[-1]
    dbg.write(f"Shape: msg=2^{r['log_msg']}, block=2^{r['log_block']}, rows={r['rows']}\n\n")
    dbg.write("| Step | Time |\n")
    dbg.write("|------|------|\n")
    dbg.write(f"| Reed-Solomon (Metal FFT) | {r['rs']} |\n")
    dbg.write(f"| Merkle tree (CPU) | {r['merkle']} |\n")
    dbg.write(f"| **Total** | **{r['total']}** |\n")
    dbg.write("\n")

# Brakedown
if brakedown_steps:
    dbg.write("## Brakedown (Linear-Time Encoding + Merkle)\n\n")
    dbg.write("Parameters from Table 2 of ePrint 2023/769.\n\n")
    dbg.write("| Shape | delta | rho | alpha | c | d | n0 | Encode | Merkle | **Total** |\n")
    dbg.write("|-------|-------|-----|-------|---|---|----|--------|--------|----------|\n")
    seen = set()
    for b in brakedown_steps:
        key = f"{b['log_n']} {b['log_m']} {b['delta']}"
        if key in seen:
            continue
        seen.add(key)
        shape = f"2^{b['log_n']}x2^{b['log_m']}"
        dbg.write(f"| {shape} | {b['delta']} | {b['rho']} | {b['alpha']} | {b['c']} | {b['d']} | {b['n0']} | {b['encode']} | {b['merkle']} | **{b['total']}** |\n")
    dbg.write("\n")

if brakedown_metal_steps:
    dbg.write("## Brakedown — Metal GPU (Linear-Time Encoding + Merkle)\n\n")
    dbg.write("| Shape | delta | rho | alpha | c | d | n0 | Encode | Merkle | **Total** |\n")
    dbg.write("|-------|-------|-----|-------|---|---|----|--------|--------|----------|\n")
    seen = set()
    for b in brakedown_metal_steps:
        key = f"{b['log_n']} {b['log_m']} {b['delta']}"
        if key in seen:
            continue
        seen.add(key)
        shape = f"2^{b['log_n']}x2^{b['log_m']}"
        dbg.write(f"| {shape} | {b['delta']} | {b['rho']} | {b['alpha']} | {b['c']} | {b['d']} | {b['n0']} | {b['encode']} | {b['merkle']} | **{b['total']}** |\n")
    dbg.write("\n")

# Summary comparison

# Ligerito detail section
if ligerito_steps:
    dbg.write("## Ligerito Recursive PCS\n\n")
    dbg.write("| Config | Field | Shape | Prover | Proof size | Transcript |\n")
    dbg.write("|--------|-------|-------|--------|-----------|------------|\n")
    for l in ligerito_steps:
        field = l.get('field', '32')
        variant = l.get('variant', '')
        variant_suffix = ' (GPU-hash)' if variant == 'gpuhash' else ''
        shape = f"n=2^{l['log_n']} rows={l['rows']}"
        dbg.write(f"| config_{l['log_n']}{variant_suffix} | GF(2^{field}) | {shape} | {l['prover']} | {l['proof_kb']} KB | {l['transcript']} entries |\n")
    dbg.write("\n")

    # Per-config step breakdown (only if LIGERITO_TIMING was set)
    has_breakdown = any(l.get('breakdown') for l in ligerito_steps)
    if has_breakdown:
        dbg.write("### Step breakdown\n\n")
        for l in ligerito_steps:
            breakdown = l.get('breakdown', [])
            if not breakdown:
                continue
            field = l.get('field', '32')
            variant = l.get('variant', '')
            variant_suffix = ' (GPU-hash)' if variant == 'gpuhash' else ''
            label = f"config_{l['log_n']}{variant_suffix} GF(2^{field})"
            dbg.write(f"**{label}** — total: {l['prover']}, proof: {l['proof_kb']} KB\n\n")
            dbg.write("| Step | Time |\n")
            dbg.write("|------|------|\n")
            for name, t in breakdown:
                dbg.write(f"| {name} | {t} |\n")
            dbg.write("\n")
            proof_bd = l.get('proof_breakdown', [])
            if proof_bd:
                dbg.write("Proof size breakdown:\n\n")
                for line in proof_bd:
                    dbg.write(f"- {line}\n")
                dbg.write("\n")


# Dedicated gpuhash breakdown table with per-step timings.
if gpuhash_sync_steps or gpuhash_pipelined_steps:
    dbg.write(f"## CPU-Encode + GPU-Hash Breakdown (hasher={active_hasher})\n\n")
    if gpuhash_sync_steps:
        dbg.write("### Sync (CPU encode → GPU hash → CPU tree build)\n\n")
        dbg.write("| Scheme | Shape | Encode | GPU hash | Build | Total |\n")
        dbg.write("|--------|-------|--------|----------|-------|-------|\n")
        for g in gpuhash_sync_steps:
            dbg.write(f"| {g['label']} | {g['shape']} | {g['encode']} | {g['gpu_hash']} | {g['build']} | **{g['total']}** |\n")
        dbg.write("\n")
    if gpuhash_pipelined_steps:
        dbg.write("### Pipelined (CPU encode ‖ GPU hash msg → GPU hash parity → build)\n\n")
        dbg.write("| Scheme | Shape | Encode | Msg hash | Parity hash | Build | Total |\n")
        dbg.write("|--------|-------|--------|----------|-------------|-------|-------|\n")
        for g in gpuhash_pipelined_steps:
            dbg.write(f"| {g['label']} | {g['shape']} | {g['encode']} | {g['msg_hash']} | {g['parity_hash']} | {g['build']} | **{g['total']}** |\n")
        dbg.write("\n")

# =====================================================================
# CPU-only summary with median support
# =====================================================================

# =====================================================================
# System × Execution-Variant matrix summary
# Rows = specific configs, Columns = CPU / Metal / GPU-hash / Pipelined
# =====================================================================

# grid[config_name][exec_variant] = [secs_values]
grid = defaultdict(lambda: defaultdict(list))

# --- Bolt ---
for b in bolt_steps:
    backend = b.get('backend', 'cpu')
    variant = 'CPU' if backend == 'cpu' else 'Metal'
    grid['Bolt d=8'][variant].append(parse_duration(b['total']))

for b in bolt_iso_steps:
    grid['Bolt iso']['CPU'].append(parse_duration(b.get('total', '')))
for b in bolt_iso_metal_steps:
    grid['Bolt iso']['Metal'].append(parse_duration(b.get('total', '')))

for b in bolt_preprocess_steps:
    grid['Bolt preprocess']['CPU'].append(parse_duration(b.get('total', '')))
for b in bolt_preprocess_metal_steps:
    grid['Bolt preprocess']['Metal'].append(parse_duration(b.get('total', '')))

for b in bolt_xor_steps:
    grid['Bolt XOR']['CPU'].append(parse_duration(b.get('total', '')))
for b in bolt_xor_metal_steps:
    grid['Bolt XOR']['Metal'].append(parse_duration(b.get('total', '')))

for b in bolt_direct_steps:
    grid['Bolt direct']['CPU'].append(parse_duration(b.get('total', '')))

# --- Bolt32 ---
for b in bolt32_steps:
    grid[f"Bolt32 d={b['degree']}"]['CPU'].append(parse_duration(b['total']))
for b in bolt32_metal_steps:
    grid[f"Bolt32 d={b['degree']}"]['Metal'].append(parse_duration(b.get('total', '')))

# --- Metal pipelined ---
for p in bolt_metal_pipelined_steps:
    name = p.get('name', '')
    if 'bolt32' in name.lower():
        if 'd8' in name: cfg = 'Bolt32 d=8'
        elif 'd12' in name: cfg = 'Bolt32 d=12'
        else: cfg = 'Bolt32 d=16'
    elif 'xor' in name.lower(): cfg = 'Bolt XOR'
    elif 'preprocess' in name.lower(): cfg = 'Bolt preprocess'
    elif 'brakedown' in name.lower():
        shape = p.get('shape', '')
        if 'delta=0.02' in shape: cfg = 'Brakedown delta=0.02'
        else: cfg = 'Brakedown delta=0.07'
    else: cfg = 'Bolt d=8'
    pipe_per = p.get('pipe_per', '')
    if pipe_per:
        grid[cfg]['Metal pipe'].append(parse_duration(pipe_per))

# --- RAA ---
for r in raa_merkle_steps:
    shape = f"m=2^{r['log_m']}"
    grid[f"RAA {shape}"]['CPU'].append(parse_duration(r['total']))
for r in raa_metal_steps:
    shape = f"m=2^{r['log_m']}"
    grid[f"RAA {shape}"]['Metal'].append(parse_duration(r.get('total', '')))

# --- RS ---
for r in rs_steps:
    grid['RS']['CPU'].append(parse_duration(r['total']))
for r in rs_metal_steps:
    grid['RS']['Metal'].append(parse_duration(r.get('total', '')))

# --- Brakedown ---
for b in brakedown_steps:
    grid[f"Brakedown {b['delta']}"]['CPU'].append(parse_duration(b['total']))
for b in brakedown_metal_steps:
    grid[f"Brakedown {b.get('delta','')}"]['Metal'].append(parse_duration(b.get('total', '')))

# --- GPU-hash sync/pipelined (label maps to a config) ---
gpuhash_label_map = {
    'bolt': 'Bolt d=8', 'bolt_xor': 'Bolt XOR', 'bolt_preprocess': 'Bolt preprocess',
    'bolt_iso': 'Bolt iso', 'bolt_direct': 'Bolt direct',
    'bolt32_d8': 'Bolt32 d=8', 'bolt32_d12': 'Bolt32 d=12', 'bolt32_d16': 'Bolt32 d=16',
    'raa': 'RAA m=2^23', 'interleaved_rs': 'RS',
    'brakedown': 'Brakedown delta=0.07',
}
def resolve_gpuhash_cfg(g):
    label = g['label']
    shape = g.get('shape', '')
    cfg = gpuhash_label_map.get(label, label)
    # Disambiguate brakedown delta=0.02 vs delta=0.07 by shape
    if label == 'brakedown' and 'delta=0.02' in shape:
        cfg = 'Brakedown delta=0.02'
    elif label == 'brakedown' and 'delta=0.07' in shape:
        cfg = 'Brakedown delta=0.07'
    # Disambiguate RAA small (m=2^22) vs big (m=2^23) by shape
    if label == 'raa' and '2^22' in shape:
        cfg = 'RAA m=2^22'
    return cfg

for g in gpuhash_sync_steps:
    cfg = resolve_gpuhash_cfg(g)
    grid[cfg]['GPU-hash sync'].append(parse_duration(g['total']))
for g in gpuhash_pipelined_steps:
    cfg = resolve_gpuhash_cfg(g)
    grid[cfg]['GPU-hash pipe'].append(parse_duration(g['total']))

# --- Ligerito ---
for l in ligerito_steps:
    field = l.get('field', '32')
    variant = l.get('variant', '')
    field_label = '32→128' if field == '32' else '128'
    cfg = f"Ligerito {field_label} 2^{l['log_n']}"
    if variant == 'gpuhash':
        grid[cfg]['GPU-hash sync'].append(parse_duration(l['prover']))
    elif variant == 'metal':
        grid[cfg]['Metal'].append(parse_duration(l['prover']))
    else:
        grid[cfg]['CPU'].append(parse_duration(l['prover']))


# --- Render the matrix ---
if grid:
    out.write("## Summary Matrix")
    if repeat_count > 1:
        out.write(f" (median of {repeat_count} runs)")
    out.write("\n\n")

    all_variants = set()
    for cfg in grid:
        all_variants |= set(grid[cfg].keys())
    variant_order = [v for v in ['CPU', 'Metal', 'Metal pipe', 'GPU-hash sync', 'GPU-hash pipe'] if v in all_variants]

    row_order_prefixes = ['Bolt d=', 'Bolt iso', 'Bolt direct', 'Bolt preprocess', 'Bolt XOR',
                          'Bolt32', 'RAA', 'RS', 'Brakedown', 'Ligerito 32', 'Ligerito 128']
    def row_sort_key(name):
        for i, p in enumerate(row_order_prefixes):
            if name.startswith(p):
                return (i, name)
        return (len(row_order_prefixes), name)

    sorted_configs = sorted(grid.keys(), key=row_sort_key)

    hdr = "| System"
    for v in variant_order:
        hdr += f" | {v}"
    hdr += " |"
    sep = "|---"
    for _ in variant_order:
        sep += "|---:"
    sep += "|"

    out.write(f"{hdr}\n{sep}\n")
    for cfg in sorted_configs:
        row_data = grid[cfg]
        best_v = None
        best_secs = float('inf')
        for v in variant_order:
            if v in row_data:
                med = median_val(row_data[v])
                if med < best_secs:
                    best_secs = med
                    best_v = v

        row = f"| {cfg}"
        for v in variant_order:
            if v in row_data:
                med = median_val(row_data[v])
                t = fmt_duration(med)
                marker = " **◀**" if v == best_v and len([vv for vv in variant_order if vv in row_data]) > 1 else ""
                row += f" | {t}{marker}"
            else:
                row += " | —"
        row += " |"
        out.write(f"{row}\n")
    out.write("\n")

# --- Sumcheck table ---
if sumcheck_steps:
    out.write("## Sumcheck (standalone)\n\n")
    # Build matrix: rows = field, cols = sizes
    sc_data = {}  # (field, log_n) -> [time_str]
    sc_sizes = set()
    for s in sumcheck_steps:
        key = (s['field'], s['log_n'])
        sc_data.setdefault(key, []).append(s['time'])
        sc_sizes.add(s['log_n'])
    sc_sizes = sorted(sc_sizes)
    fields = sorted(set(s['field'] for s in sumcheck_steps))

    hdr = "| Field"
    for sz in sc_sizes:
        hdr += f" | 2^{sz}"
    hdr += " |"
    sep = "|---"
    for _ in sc_sizes:
        sep += "|---:"
    sep += "|"
    out.write(f"{hdr}\n{sep}\n")
    for f in fields:
        row = f"| GF(2^{f})"
        for sz in sc_sizes:
            times = sc_data.get((f, sz), [])
            if times:
                if repeat_count > 1:
                    secs = [parse_duration(t) for t in times]
                    row += f" | {fmt_duration(median_val(secs))}"
                else:
                    row += f" | {times[-1]}"
            else:
                row += " | —"
        row += " |"
        out.write(f"{row}\n")
    out.write("\n")

text = out.getvalue()
debug_text = dbg.getvalue()
if output_file:
    with open(output_file, "w") as f:
        f.write(text)
    debug_file = output_file.rsplit('.', 1)
    debug_file = f"{debug_file[0]}.debug.{debug_file[1]}" if len(debug_file) > 1 else f"{output_file}.debug"
    with open(debug_file, "w") as f:
        f.write(debug_text)
    print(f"Summary written to {output_file}", file=sys.stderr)
    print(f"Debug details written to {debug_file}", file=sys.stderr)
else:
    print(text, end="")
    print("\n--- Debug details ---\n", file=sys.stderr)
    print(debug_text, end="", file=sys.stderr)
PYEOF

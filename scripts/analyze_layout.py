#!/usr/bin/env python3
"""
Per-scheme layout analysis from bench markdown outputs.

Usage:
    ./scripts/analyze_layout.py /tmp/bench_*.md

Reads multiple markdown files (e.g. those written by
scripts/hash_comparison_table.sh into /tmp/bench_<hasher>_<scheme>.md)
and merges them under a canonical (scheme, hasher) key. Each file
usually contains only ONE variant (CPU, metal, gpuhash-sync, …) so
merging across files is how we get a full picture for a single scheme.

For each (scheme, hasher) we emit:
    * per-stage times (CPU encode, CPU hash, GPU encode, GPU hash)
    * "encode home" / "hash home" — which hardware is each stage better on
    * predicted best layout from the ratio rule (90/110 %)
    * measured totals ranked, with the actual winner marked
    * hideable slice = min(encode, hash) for each pipeline layout
"""

import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

TIME_RE = re.compile(r"([\d.]+)\s*(µs|ms|s)")

def parse_time(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    m = TIME_RE.search(s.strip().replace("**", ""))
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2)
    return {"µs": val / 1e6, "ms": val / 1e3, "s": val}[unit]

def fmt_time(t: Optional[float]) -> str:
    if t is None:
        return "   —  "
    if t >= 1.0:
        return f"{t:.2f}s"
    if t >= 1e-3:
        return f"{t*1000:.0f}ms"
    return f"{t*1e6:.0f}µs"

@dataclass
class Stages:
    # CPU-only variant.
    cpu_encode:  Optional[float] = None  # expander + rs
    cpu_merkle:  Optional[float] = None
    cpu_total:   Optional[float] = None

    # Metal sync variant.
    gpu_encode:  Optional[float] = None  # expander + rs on GPU
    gpu_cpu_merkle: Optional[float] = None  # CPU merkle after GPU encode
    metal_total: Optional[float] = None

    # gpuhash sync variant.
    gpuhash_sync_encode: Optional[float] = None
    gpuhash_sync_gpu_hash: Optional[float] = None
    gpuhash_sync_build: Optional[float] = None
    gpuhash_sync_total: Optional[float] = None

    # gpuhash pipelined variant.
    gpuhash_pipe_total: Optional[float] = None

    # metal pipelined variant (from "Metal GPU — Pipelined" section).
    metal_pipe_seq: Optional[float] = None
    metal_pipe_pipe: Optional[float] = None

    def merge(self, other: "Stages") -> None:
        for f in fields(self):
            v = getattr(other, f.name)
            if v is not None and getattr(self, f.name) is None:
                setattr(self, f.name, v)

# Mapping from the various H2 heading prefixes we see in
# run_benchmarks.sh markdown to a canonical scheme name. Metal variants
# map to the same canonical scheme — we use the variant field of Stages
# to tell them apart.
SECTION_TO_SCHEME = [
    # order matters: longer prefixes first so "Bolt XOR — Metal" doesn't
    # match "Bolt XOR" prematurely.
    ("Bolt XOR — Metal GPU",          "bolt-xor",        "metal"),
    ("Bolt XOR",                      "bolt-xor",        "cpu"),
    ("Bolt Iso — Metal GPU",          "bolt-iso",        "metal"),
    ("Bolt Iso",                      "bolt-iso",        "cpu"),
    ("Bolt Preprocess — Metal GPU",   "bolt-preprocess", "metal"),
    ("Bolt Preprocess",               "bolt-preprocess", "cpu"),
    ("Bolt32 — Metal GPU",            "bolt32",          "metal"),
    ("Bolt32",                        "bolt32",          "cpu"),
    ("Bolt Metal GPU",                "bolt",            "metal"),
    ("Bolt CPU",                      "bolt",            "cpu"),
]

# Normalise the gpuhash/pipelined labels that quick_bench emits (with
# underscores) to the canonical hyphen form.
LABEL_NORMALISE = {
    "bolt":             "bolt",
    "bolt_direct":      "bolt-direct",
    "bolt_iso":         "bolt-iso",
    "bolt_preprocess":  "bolt-preprocess",
    "bolt_xor":         "bolt-xor",
    "bolt32":           "bolt32",
    "bolt32_d8":        "bolt32",  # all d=* map to bolt32 base
    "bolt32_d12":       "bolt32",
    "bolt32_d16":       "bolt32",
    "interleaved_rs":   "rs",
    "brakedown":        "brakedown",
    "raa":              "raa",
}

def norm_scheme(raw: str) -> str:
    return LABEL_NORMALISE.get(raw, raw.replace("_", "-"))

def parse_machine(text: str) -> str:
    """Return a short machine tag like 'Apple M4 Max (14 cores)' for
    cross-machine grouping. Falls back to hostname or 'unknown'."""
    chip_m = re.search(r"\*\*Chip\*\*:\s*(.+)", text)
    cores_m = re.search(r"\*\*Cores\*\*:\s*(\S+)", text)
    host_m = re.search(r"\*\*Host\*\*:\s*`([^`]+)`", text)
    if chip_m:
        label = chip_m.group(1).strip()
        if cores_m:
            label += f" ({cores_m.group(1)} cores)"
        return label
    if host_m:
        return host_m.group(1).strip()
    return "unknown"

def _split_combined_runs(text: str) -> list[str]:
    """Split a combined markdown (produced by
    `hash_comparison_table.sh` stitching per-bench files together) into
    individual per-run chunks. Each run starts with the
    `# Benchmark Results` H1 that `run_benchmarks.sh` emits. A single-
    run file produces a one-element list containing the whole text."""
    marker = re.compile(r"^# Benchmark Results\b", re.MULTILINE)
    positions = [m.start() for m in marker.finditer(text)]
    if len(positions) <= 1:
        return [text]
    chunks: list[str] = []
    for i, start in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        chunks.append(text[start:end])
    return chunks

def parse_markdown(text: str) -> dict[tuple[str, str, str], Stages]:
    """Parse one markdown file, which may be either a single per-run
    markdown or a concatenation of multiple runs. Keys are
    (machine, scheme, hasher) so runs from different hosts / hashers
    don't merge. Data is merged across runs within the same key."""
    out: dict[tuple[str, str, str], Stages] = {}
    for chunk in _split_combined_runs(text):
        for k, v in _parse_one_run(chunk).items():
            out.setdefault(k, Stages()).merge(v)
    return out

def _parse_one_run(text: str) -> dict[tuple[str, str, str], Stages]:
    out: dict[tuple[str, str, str], Stages] = {}

    hasher_m = re.search(r"Active hasher.*?`([^`]+)`", text)
    hasher = hasher_m.group(1) if hasher_m else "unknown"
    machine = parse_machine(text)

    def st(scheme: str) -> Stages:
        return out.setdefault((machine, scheme, hasher), Stages())

    # Split into per-H2-section chunks so we can parse each independently.
    # Each chunk starts with "## HEADING\n" and runs until the next H2.
    chunks: list[tuple[str, str]] = []
    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.DOTALL | re.MULTILINE):
        chunks.append((m.group(1).strip(), m.group(2)))

    for heading, body in chunks:
        # Match against SECTION_TO_SCHEME prefixes.
        matched = None
        for prefix, scheme, variant in SECTION_TO_SCHEME:
            if heading.startswith(prefix):
                matched = (scheme, variant)
                break
        if matched is None:
            continue
        scheme, variant = matched

        exp = re.search(r"\| (?:Expander[^|]*|Conway Expander[^|]*) \| ([^|]+)\|", body)
        rs  = re.search(r"\| Reed-Solomon[^|]*\| ([^|]+)\|", body)
        mk  = re.search(r"\| Merkle tree[^|]*\| ([^|]+)\|", body)
        tot = re.search(r"\| \*\*Total\*\* \| \*\*([^|]+)\*\* \|", body)
        e = parse_time(exp.group(1)) if exp else None
        r = parse_time(rs.group(1)) if rs else None
        m_ = parse_time(mk.group(1)) if mk else None
        t = parse_time(tot.group(1)) if tot else None

        s = st(scheme)
        encode_sum = None
        if e is not None and r is not None:
            encode_sum = e + r
        elif e is not None:
            encode_sum = e

        if variant == "cpu":
            if encode_sum is not None:
                s.cpu_encode = encode_sum
            if m_ is not None:
                s.cpu_merkle = m_
            if t is not None:
                s.cpu_total = t
        elif variant == "metal":
            if encode_sum is not None:
                s.gpu_encode = encode_sum
            if m_ is not None:
                s.gpu_cpu_merkle = m_
            if t is not None:
                s.metal_total = t

    # Metal GPU — Pipelined variants section.
    for block in re.finditer(
        r"## Metal GPU — Pipelined.*?\n(?P<body>.*?)(?=\n## |\Z)",
        text, re.DOTALL,
    ):
        body = block.group("body")
        for row in re.finditer(
            r"\| ([a-zA-Z0-9_]+)[^|]*\| ([^|]+)\| ([^|]+)\| \*\*([\d.]+x)\*\* \|",
            body,
        ):
            raw = row.group(1)
            # Strip trailing _metal_pipelined et al.
            base = re.sub(r"_metal_pipelined$", "", raw)
            scheme = norm_scheme(base)
            seq = parse_time(row.group(2))
            pipe = parse_time(row.group(3))
            s = st(scheme)
            s.metal_pipe_seq = seq
            s.metal_pipe_pipe = pipe

    # gpuhash sync table.
    for block in re.finditer(
        r"### Sync \(CPU encode.*?\n(?P<body>.*?)(?=\n### |\n## |\Z)",
        text, re.DOTALL,
    ):
        body = block.group("body")
        for row in re.finditer(
            r"\| ([a-zA-Z0-9_]+) \| [^|]+\| ([^|]+)\| ([^|]+)\| ([^|]+)\| \*\*([^|]+)\*\* \|",
            body,
        ):
            scheme = norm_scheme(row.group(1))
            s = st(scheme)
            s.gpuhash_sync_encode   = parse_time(row.group(2))
            s.gpuhash_sync_gpu_hash = parse_time(row.group(3))
            s.gpuhash_sync_build    = parse_time(row.group(4))
            s.gpuhash_sync_total    = parse_time(row.group(5))

    # gpuhash pipelined table (we only pull the total — the per-stage
    # breakdown isn't strictly needed for the analysis).
    for block in re.finditer(
        r"### Pipelined \(CPU encode.*?\n(?P<body>.*?)(?=\n### |\n## |\Z)",
        text, re.DOTALL,
    ):
        body = block.group("body")
        for row in re.finditer(
            r"\| ([a-zA-Z0-9_]+) \| [^|]+\| [^|]+\| [^|]+\| [^|]+\| [^|]+\| \*\*([^|]+)\*\* \|",
            body,
        ):
            scheme = norm_scheme(row.group(1))
            s = st(scheme)
            s.gpuhash_pipe_total = parse_time(row.group(2))

    return out

def analyze(scheme: str, hasher: str, st: Stages, machine: Optional[str] = None) -> str:
    title = f"### {scheme} · {hasher}"
    if machine:
        title += f" · _{machine}_"
    lines = [title]
    lines.append("")
    lines.append("| Stage | Time |")
    lines.append("|---|---|")
    lines.append(f"| CPU encode (expander + rs) | {fmt_time(st.cpu_encode)} |")
    lines.append(f"| CPU merkle (hash + build)  | {fmt_time(st.cpu_merkle)} |")
    lines.append(f"| GPU encode                 | {fmt_time(st.gpu_encode)} |")
    lines.append(f"| GPU hash (gpuhash sync)    | {fmt_time(st.gpuhash_sync_gpu_hash)} |")
    lines.append(f"| CPU merkle under metal     | {fmt_time(st.gpu_cpu_merkle)} |")
    lines.append("")

    cpu_enc  = st.cpu_encode
    cpu_hash = st.cpu_merkle
    gpu_enc  = st.gpu_encode
    gpu_hash = st.gpuhash_sync_gpu_hash

    # Encode home.
    if cpu_enc is not None and gpu_enc is not None:
        if gpu_enc < cpu_enc * 0.9:
            enc_home = "GPU"
            enc_reason = f"GPU encode ({fmt_time(gpu_enc)}) is ≥10 % faster than CPU ({fmt_time(cpu_enc)}) — cheap expander, GPU is the right home"
        elif gpu_enc > cpu_enc * 1.1:
            enc_home = "CPU"
            enc_reason = f"GPU encode ({fmt_time(gpu_enc)}) is ≥10 % slower than CPU ({fmt_time(cpu_enc)}) — expander work doesn't map well to GPU"
        else:
            enc_home = "either (close)"
            enc_reason = f"GPU ({fmt_time(gpu_enc)}) and CPU ({fmt_time(cpu_enc)}) encode times within 10 %"
    else:
        enc_home, enc_reason = "unknown", "missing CPU and/or GPU encode data"

    # Hash home.
    if cpu_hash is not None and gpu_hash is not None:
        if gpu_hash < cpu_hash * 0.9:
            hash_home = "GPU"
            hash_reason = f"GPU hash ({fmt_time(gpu_hash)}) is ≥10 % faster than CPU ({fmt_time(cpu_hash)}) — likely a slow CPU hasher"
        elif gpu_hash > cpu_hash * 1.1:
            hash_home = "CPU"
            hash_reason = f"GPU hash ({fmt_time(gpu_hash)}) is ≥10 % slower than CPU ({fmt_time(cpu_hash)}) — HW-accelerated CPU path"
        else:
            hash_home = "either (close)"
            hash_reason = f"GPU ({fmt_time(gpu_hash)}) ≈ CPU ({fmt_time(cpu_hash)})"
    else:
        hash_home, hash_reason = "unknown", "missing CPU merkle and/or GPU hash data"

    lines.append(f"- **Encode home**: {enc_home} — {enc_reason}")
    lines.append(f"- **Hash home**:   {hash_home} — {hash_reason}")

    # Predicted layout.
    layout = None
    rationale = None
    if enc_home == "CPU" and hash_home == "GPU":
        layout = "gpuhash-pipelined"
        rationale = "CPU faster at encode, GPU faster at hash"
    elif enc_home == "GPU" and hash_home == "CPU":
        layout = "metal-pipelined"
        rationale = "GPU faster at encode, CPU faster at hash"
    elif enc_home == "CPU" and hash_home == "CPU":
        layout = "cpu sequential (GPU loses both)"
        rationale = "both stages are faster on CPU; a pipeline can still give a small within-CPU overlap via threadpool, not through GPU"
    elif enc_home == "GPU" and hash_home == "GPU":
        layout = "metal-pipelined or gpuhash-pipelined — whichever hides the larger stage"
        rationale = "both stages are faster on GPU; the pipeline still wants the two halves on different hardware"
    if layout is not None:
        lines.append(f"- **Predicted best layout**: **{layout}** — {rationale}")

    # Measured totals, ranked.
    measured = {
        "cpu sequential":    st.cpu_total,
        "metal sequential":  st.metal_total,
        "metal pipelined":   st.metal_pipe_pipe,
        "gpuhash sync":      st.gpuhash_sync_total,
        "gpuhash pipelined": st.gpuhash_pipe_total,
    }
    measured = {k: v for k, v in measured.items() if v is not None}
    if measured:
        best = min(measured, key=lambda k: measured[k])
        lines.append("")
        lines.append("**Measured totals:**")
        for k, v in sorted(measured.items(), key=lambda kv: kv[1]):
            mark = " ← **fastest**" if k == best else ""
            lines.append(f"  - {k}: {fmt_time(v)}{mark}")

    # Hideable slices.
    bits = []
    if cpu_enc is not None and gpu_hash is not None:
        slice_gh = min(cpu_enc, gpu_hash)
        tag = "encode" if cpu_enc < gpu_hash else "hash"
        bits.append(
            f"- **gpuhash-pipelined hideable slice**: "
            f"min(CPU encode, GPU hash) = {fmt_time(slice_gh)} ({tag} is shorter)"
        )
    if gpu_enc is not None and st.gpu_cpu_merkle is not None:
        slice_m = min(gpu_enc, st.gpu_cpu_merkle)
        tag = "encode" if gpu_enc < st.gpu_cpu_merkle else "hash"
        bits.append(
            f"- **metal-pipelined hideable slice**: "
            f"min(GPU encode, CPU hash under metal) = {fmt_time(slice_m)} ({tag} is shorter)"
        )
    if bits:
        lines.append("")
        lines.extend(bits)

    return "\n".join(lines)

def cross_machine_table(results: dict[tuple[str, str, str], Stages]) -> str:
    """Emit a side-by-side cross-machine comparison: for each (scheme,
    hasher), show the fastest total per machine and the winning layout.
    Only emitted if ≥2 machines are present in the data."""
    machines = sorted({k[0] for k in results.keys()})
    if len(machines) < 2:
        return ""

    pairs = sorted({(k[1], k[2]) for k in results.keys()})

    out: list[str] = []
    out.append("## Cross-machine comparison")
    out.append("")
    out.append(
        "For each (scheme, hasher), shows the fastest measured total and the "
        "winning layout on each machine. **Bold** marks the overall fastest; "
        "rows where different machines pick different layouts are "
        "_crossovers_ and worth investigating."
    )
    out.append("")

    header = "| Scheme | Hasher |"
    sep    = "|--------|--------|"
    for m in machines:
        header += f" {m} (time / layout) |"
        sep    += "--------|"
    out.append(header)
    out.append(sep)

    for (scheme, hasher) in pairs:
        cells = []
        times: dict[str, float] = {}
        for m in machines:
            st = results.get((m, scheme, hasher))
            if st is None:
                cells.append("—")
                continue
            measured = {
                "cpu seq":           st.cpu_total,
                "metal seq":         st.metal_total,
                "metal-pipelined":   st.metal_pipe_pipe,
                "gpuhash sync":      st.gpuhash_sync_total,
                "gpuhash-pipelined": st.gpuhash_pipe_total,
            }
            measured = {k: v for k, v in measured.items() if v is not None}
            if not measured:
                cells.append("—")
                continue
            best = min(measured, key=lambda k: measured[k])
            times[m] = measured[best]
            cells.append((best, measured[best]))

        if not times:
            continue
        overall_fastest = min(times.values())

        row_cells = []
        for m, cell in zip(machines, cells):
            if cell == "—":
                row_cells.append("—")
                continue
            label, t = cell
            s = f"{fmt_time(t)} ({label})"
            if t == overall_fastest:
                s = f"**{s}**"
            row_cells.append(s)

        out.append(f"| {scheme} | {hasher} | " + " | ".join(row_cells) + " |")

    out.append("")

    # Crossover highlights: rows where machines disagree on layout.
    crossovers = []
    for (scheme, hasher) in pairs:
        layouts: dict[str, str] = {}
        for m in machines:
            st = results.get((m, scheme, hasher))
            if st is None:
                continue
            measured = {
                "cpu seq":           st.cpu_total,
                "metal seq":         st.metal_total,
                "metal-pipelined":   st.metal_pipe_pipe,
                "gpuhash sync":      st.gpuhash_sync_total,
                "gpuhash-pipelined": st.gpuhash_pipe_total,
            }
            measured = {k: v for k, v in measured.items() if v is not None}
            if measured:
                layouts[m] = min(measured, key=lambda k: measured[k])
        unique = set(layouts.values())
        if len(unique) >= 2:
            crossovers.append((scheme, hasher, layouts))

    if crossovers:
        out.append("### Crossovers (machines disagree on best layout)")
        out.append("")
        for scheme, hasher, layouts in crossovers:
            out.append(f"- **{scheme} · {hasher}**:")
            for m, layout in layouts.items():
                out.append(f"    - {m}: `{layout}`")
        out.append("")
    return "\n".join(out)

def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1
    results: dict[tuple[str, str, str], Stages] = {}
    for arg in argv[1:]:
        path = Path(arg)
        if not path.exists():
            print(f"skip missing: {arg}", file=sys.stderr)
            continue
        text = path.read_text(errors="replace")
        for k, v in parse_markdown(text).items():
            results.setdefault(k, Stages()).merge(v)

    if not results:
        print("No data parsed. Pass markdown files produced by run_benchmarks.sh.",
              file=sys.stderr)
        return 1

    # Group by (machine, scheme). Sort so output is stable.
    machines = sorted({k[0] for k in results.keys()})

    print("# Layout analysis")
    print()
    print("_Generated by `scripts/analyze_layout.py` from per-variant markdown "
          "files. 'Encode home' and 'Hash home' come from the 90/110 % ratio "
          "rule; the predicted layout matches the session rule: put each stage "
          "on the faster hardware and let the two halves pipeline._")
    print()
    print(f"**Machines found**: {len(machines)}  ")
    for m in machines:
        print(f"- {m}")
    print()

    # Cross-machine comparison first if we have >1 machine.
    cross = cross_machine_table(results)
    if cross:
        print(cross)
        print()

    # Per-machine per-scheme detail.
    for machine in machines:
        if len(machines) > 1:
            print(f"## Detail: {machine}")
            print()
        by_scheme: dict[str, list[tuple[str, Stages]]] = {}
        for (m, scheme, hasher), st in results.items():
            if m != machine:
                continue
            by_scheme.setdefault(scheme, []).append((hasher, st))
        for scheme in sorted(by_scheme):
            for hasher, st in sorted(by_scheme[scheme]):
                print(analyze(scheme, hasher, st,
                              machine=machine if len(machines) > 1 else None))
                print()
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))

#!/usr/bin/env julia
#
# merkle_proof_size.jl
#
# Drive the Julia-Ligerito MerkleTree package to produce an actual batched
# merkle proof and measure its size, so we can cross-check the simulator in
# ligerito-publish/src/bin/code_queries.rs against the real Julia reference.
#
# Usage:
#   julia --project=<ligerito-impl>/MerkleTree scripts/merkle_proof_size.jl \
#         <log_leaves> <queries> <leaf_bytes>
#
#   e.g.  julia --project=../ligerito-impl/MerkleTree \
#               scripts/merkle_proof_size.jl 23 3406 512
#
# Notes:
#   * The sibling count (and therefore the batched "sibling bytes" component
#     of the proof) depends only on the tree size and the query pattern, NOT
#     on the leaf contents. So to keep memory usage reasonable we build the
#     tree over small 16-byte dummy leaves (4 × UInt32) regardless of what
#     was passed as `leaf_bytes`. We then compute the *logical* opened-leaf
#     bytes separately as `q × leaf_bytes` — exactly what a real Ligerito
#     opening would transmit for a leaf of that size.
#   * Requires `MerkleTree` and `StatsBase` in the active project.
#
# Output: prints the full proof-size breakdown, mirroring the format that
# `code_queries` produces, so the two can be diffed directly.

using Pkg
using Printf
try
    using MerkleTree
catch
    error("MerkleTree package not found — run with: julia --project=<ligerito-impl>/MerkleTree ...")
end
using StatsBase
using Random

function parse_args()
    if length(ARGS) != 3
        println(stderr, "Usage: julia merkle_proof_size.jl <log_leaves> <queries> <leaf_bytes>")
        exit(1)
    end
    log_leaves = parse(Int, ARGS[1])
    queries    = parse(Int, ARGS[2])
    leaf_bytes = parse(Int, ARGS[3])
    return (log_leaves, queries, leaf_bytes)
end

function fmt_bytes(b::Integer)
    KB = 1024.0
    MB = KB * 1024.0
    GB = MB * 1024.0
    bf = Float64(b)
    if bf >= GB
        return @sprintf("%.2f GB (%d bytes)", bf/GB, b)
    elseif bf >= MB
        return @sprintf("%.2f MB (%d bytes)", bf/MB, b)
    elseif bf >= KB
        return @sprintf("%.2f KB (%d bytes)", bf/KB, b)
    else
        return "$b bytes"
    end
end

function main()
    log_leaves, q, leaf_bytes = parse_args()
    n = 2^log_leaves

    println("=== Julia Ligerito merkle proof size ===")
    println("  leaves              : $n  (≈ 2^$log_leaves)")
    println("  leaf bytes (logical): $leaf_bytes")
    println("  query count         : $q")

    # Build tree over 16-byte dummy leaves (4 × UInt32). The sibling count is
    # independent of leaf content, so this is sufficient to measure batching.
    Random.seed!(0xC0FFEE)
    print("  building tree…       ")
    t0 = time()
    leaves = [rand(UInt32, 4) for _ in 1:n]
    tree   = build_merkle_tree(leaves)
    t_build = time() - t0
    @printf("%.2f s\n", t_build)

    depth = get_depth(tree)
    println("  tree depth          : $depth")

    q_clamped = min(q, n)
    queries = sort(sample(1:n, q_clamped, replace=false))

    print("  proving…             ")
    t0 = time()
    proof = prove(tree, queries)
    t_prove = time() - t0
    @printf("%.2f s\n", t_prove)

    # sizeof → custom MerkleTree.jl method that returns sum-of-inner-lengths
    # (the wire payload: sum of the 32-byte sibling hashes that are actually
    # sent). summarysize → total Julia heap footprint including per-Vector
    # headers; larger than the protocol-level proof size. We report both.
    sibling_bytes     = sizeof(proof)
    heap_summary_bytes = Base.summarysize(proof)
    sibling_nodes     = sibling_bytes ÷ 32
    naive_nodes   = q_clamped * depth
    saved         = naive_nodes - sibling_nodes
    savings_pct   = 100.0 * saved / naive_nodes

    opened_leaf_bytes = q_clamped * leaf_bytes
    total_proof_bytes = sibling_bytes + opened_leaf_bytes

    println()
    @printf("  %-32s  %d\n", "naive sibling nodes (q×depth)", naive_nodes)
    @printf("  %-32s  %d\n", "batched sibling nodes",         sibling_nodes)
    @printf("  %-32s  %d  (%.2f%% fewer nodes)\n",
            "nodes saved by batching",                        saved, savings_pct)
    println()
    @printf("  %-32s  %s\n", "sibling bytes (32 × nodes)",   fmt_bytes(sibling_bytes))
    @printf("  %-32s  %s\n", "  └ Base.summarysize (heap)",  fmt_bytes(heap_summary_bytes))
    @printf("  %-32s  %s\n", "opened leaf bytes (q × leaf)", fmt_bytes(opened_leaf_bytes))
    @printf("  %-32s  %s\n", "TOTAL proof size",             fmt_bytes(total_proof_bytes))
    println()
    @printf("  Per-query average: naive siblings %.2f, batched siblings %.2f\n",
            Float64(naive_nodes) / q_clamped,
            Float64(sibling_nodes) / q_clamped)
end

main()

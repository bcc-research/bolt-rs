#!/usr/bin/env julia
#
# Generate EXACT test vectors for bit-by-bit cross-verification.
# Manually runs the recursive Ligerito prover (same logic as prover.jl)
# while recording every FS-derived challenge, then dumps:
#   * the polynomial
#   * every challenge value
#   * every transcript entry
#   * the final yr
# so Rust can replay with identical challenges and compare entries.
#
# Usage:
#   julia --project=/tmp/Ligerito.jl scripts/cross_verify_recursive_exact.jl

using JSON3
using Ligerito
using BinaryFields, MultilinearPoly, BinaryReedSolomon, MerkleTree, Sumcheck, Random, StatsBase

outfile = length(ARGS) >= 1 ? ARGS[1] : "/tmp/ligerito_recursive_exact.json"

tou32(x::BinaryElem32) = x.poly.value
tou32s(v) = UInt32[tou32(x) for x in v]

T = BinaryElem32
U = BinaryElem32
config = Ligerito.hardcoded_config_20(T, U)

# Deterministic polynomial.
rng = MersenneTwister(0xDEAD_BEEF)
poly = rand(rng, T, 2^20)

# Manual protocol replay (same as Ligerito.prover but capturing everything).
fs = Ligerito.FS(1234)
S = 250

# Step 1: Initial commit.
wtns_0 = Ligerito.ligero_commit(poly, config.initial_dims[1], config.initial_dims[2], config.initial_reed_solomon)
cm_0 = Ligerito.RecursiveLigeroCommitment(get_root(wtns_0.tree))
Ligerito.absorb!(fs, cm_0.root)

# Step 2: Partial eval challenges.
partial_evals_0 = [Ligerito.get_field(fs, U) for _ in 1:config.initial_k]

f = MultiLinearPoly(poly)
f = partial_eval(f, partial_evals_0)

# Step 3: First recursive commit.
wtns_1 = Ligerito.ligero_commit(f.evals, config.dims[1][1], config.dims[1][2], config.reed_solomon_codes[1])
cm_1 = Ligerito.RecursiveLigeroCommitment(get_root(wtns_1.tree))
Ligerito.absorb!(fs, cm_1.root)

# Step 4: Query + alpha.
rows_0 = size(wtns_0.mat, 1)
queries_0 = Ligerito.get_distinct_queries(fs, rows_0, S)
alpha = Ligerito.get_field(fs, U)

sks_vks = eval_sk_at_vks(2^f.n, T)

# Step 5: Open rows + build basis poly.
opened_rows_0 = [vec(wtns_0.mat[q, :]) for q in queries_0]

basis_poly, enforced_sum = Ligerito.induce_sumcheck_poly_parallel(
    f.n, sks_vks, opened_rows_0, partial_evals_0, queries_0, alpha)

sumcheck_prover, s1 = SumcheckProverInstance(f, MultiLinearPoly(basis_poly), enforced_sum)
Ligerito.absorb!(fs, s1)

# Step 6: Recursive folds (config_20 has 1 step, ks=[4]).
all_fold_challenges = UInt32[]
let
    for k in 1:config.ks[1]
        local ri = Ligerito.get_field(fs, U)
        local si = fold!(sumcheck_prover, ri)
        Ligerito.absorb!(fs, si)
        push!(all_fold_challenges, tou32(ri))
    end
end

# Final step: send yr.
yr = sumcheck_prover.f.evals
Ligerito.absorb!(fs, yr)

rows_1 = size(wtns_1.mat, 1)
queries_1 = Ligerito.get_distinct_queries(fs, rows_1, S)
opened_rows_1 = [vec(wtns_1.mat[q, :]) for q in queries_1]

full_transcript = [tou32s([t[1], t[2], t[3]]) for t in sumcheck_prover.transcript]

# Verify opened rows by re-reading from the matrix.
opened_rows_0_verify = [vec(wtns_0.mat[q, :]) for q in queries_0]
@assert opened_rows_0 == opened_rows_0_verify "opened rows mismatch!"

opened_rows_1 = [vec(wtns_1.mat[q, :]) for q in queries_1]

output = Dict(
    "field" => "BinaryElem32",
    "config" => "config_20",
    "n" => 2^20,
    "seed" => 0xDEAD_BEEF,
    "poly" => tou32s(poly),
    "initial_dims" => [config.initial_dims[1], config.initial_dims[2]],
    "dims_1" => [config.dims[1][1], config.dims[1][2]],
    "initial_k" => config.initial_k,
    "ks" => config.ks,
    "partial_evals_0" => tou32s(partial_evals_0),
    "queries_0" => queries_0,
    "alpha" => tou32(alpha),
    "opened_rows_0" => [tou32s(r) for r in opened_rows_0],
    "enforced_sum" => tou32(enforced_sum),
    "fold_challenges" => all_fold_challenges,
    "full_transcript" => full_transcript,
    "transcript_len" => length(sumcheck_prover.transcript),
    "final_yr" => tou32s(yr),
    "queries_1" => queries_1,
    "opened_rows_1" => [tou32s(r) for r in opened_rows_1],
    "initial_root" => collect(cm_0.root.root),
    "recursive_root_1" => collect(cm_1.root.root),
    # Full RS-encoded matrix rows for independent opened-row verification.
    # Dump a few sample rows from wtns_0 so Rust can check its own commit
    # produces the same codewords.
    "sample_row_indices" => [1, 2, 100, 1000],
    "sample_rows_0" => [tou32s(vec(wtns_0.mat[i, :])) for i in [1, 2, 100, 1000]],
    "sample_rows_1" => [tou32s(vec(wtns_1.mat[i, :])) for i in [1, 2, min(100, size(wtns_1.mat,1)), min(1000, size(wtns_1.mat,1))]],
    "wtns_0_shape" => [size(wtns_0.mat, 1), size(wtns_0.mat, 2)],
    "wtns_1_shape" => [size(wtns_1.mat, 1), size(wtns_1.mat, 2)],
)

open(outfile, "w") do io
    JSON3.pretty(io, output)
end

println("Exact test vectors written to: $outfile")
println("  transcript entries: $(length(sumcheck_prover.transcript))")
println("  fold challenges: $(length(all_fold_challenges))")
println("  partial_evals_0: $(length(partial_evals_0))")
println("  queries_0: $(length(queries_0))")
println("  queries_1: $(length(queries_1))")
println("  final yr length: $(length(yr))")
for (i, t) in enumerate(full_transcript)
    println("  transcript[$i]: ($(t[1]), $(t[2]), $(t[3]))")
end

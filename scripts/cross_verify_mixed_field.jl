#!/usr/bin/env julia
#
# Cross-verification for mixed-field Ligerito (T=BinaryElem32, U=BinaryElem128).
# Runs the Julia prover on config_20 and dumps all intermediate values
# so Rust can replay with identical challenges and compare.
#
# Usage:
#   julia --project=/tmp/Ligerito.jl --threads=auto scripts/cross_verify_mixed_field.jl

using JSON3
using Ligerito
using BinaryFields, MultilinearPoly, BinaryReedSolomon, MerkleTree, Sumcheck, Random, StatsBase

outfile = length(ARGS) >= 1 ? ARGS[1] : "/tmp/ligerito_mixed_field_vectors.json"

tou32(x::BinaryElem32) = x.poly.value
tou128(x::BinaryElem128) = x.poly.value
tou32s(v::Vector{BinaryElem32}) = UInt32[tou32(x) for x in v]
tou128s(v::Vector{BinaryElem128}) = UInt128[tou128(x) for x in v]

# Convert for JSON (UInt128 not natively supported, use string)
to_json_128(x::BinaryElem128) = string(tou128(x))
to_json_128s(v) = [to_json_128(x) for x in v]

T = BinaryElem32
U = BinaryElem128

config = Ligerito.hardcoded_config_20(T, U)

# Deterministic polynomial
rng = MersenneTwister(0xDEAD_BEEF)
poly = rand(rng, T, 2^20)

# Manual protocol replay capturing all values.
fs = Ligerito.FS(1234)
S = 250

# Step 1: Initial commit (T-typed)
wtns_0 = Ligerito.ligero_commit(poly, config.initial_dims[1], config.initial_dims[2], config.initial_reed_solomon)
cm_0 = Ligerito.RecursiveLigeroCommitment(get_root(wtns_0.tree))
Ligerito.absorb!(fs, cm_0.root)

# Step 2: Partial eval challenges (U-typed)
partial_evals_0 = [Ligerito.get_field(fs, U) for _ in 1:config.initial_k]

f = MultiLinearPoly(poly)
f = partial_eval(f, partial_evals_0)
println("f after partial_eval: n=$(f.n), len=$(length(f.evals)), type=$(eltype(f.evals))")

# Step 3: First recursive commit (U-typed)
wtns_1 = Ligerito.ligero_commit(f.evals, config.dims[1][1], config.dims[1][2], config.reed_solomon_codes[1])
cm_1 = Ligerito.RecursiveLigeroCommitment(get_root(wtns_1.tree))
Ligerito.absorb!(fs, cm_1.root)

# Step 4: Query + alpha
rows_0 = size(wtns_0.mat, 1)
queries_0 = Ligerito.get_distinct_queries(fs, rows_0, S)
alpha = Ligerito.get_field(fs, U)

sks_vks = eval_sk_at_vks(2^f.n, T)

# Step 5: Open rows + build basis poly
opened_rows_0 = [vec(wtns_0.mat[q, :]) for q in queries_0]

basis_poly, enforced_sum = Ligerito.induce_sumcheck_poly_parallel(
    f.n, sks_vks, opened_rows_0, partial_evals_0, queries_0, alpha)

println("enforced_sum: $(tou128(enforced_sum))")

sumcheck_prover, s1 = SumcheckProverInstance(f, MultiLinearPoly(basis_poly), enforced_sum)
Ligerito.absorb!(fs, s1)

# Step 6: Fold (config_20 has 1 step, ks=[4])
all_fold_challenges = U[]
let
    for k in 1:config.ks[1]
        local ri = Ligerito.get_field(fs, U)
        local si = fold!(sumcheck_prover, ri)
        Ligerito.absorb!(fs, si)
        push!(all_fold_challenges, ri)
    end
end

yr = sumcheck_prover.f.evals

full_transcript = [[to_json_128(t[1]), to_json_128(t[2]), to_json_128(t[3])] for t in sumcheck_prover.transcript]

output = Dict(
    "field_t" => "BinaryElem32",
    "field_u" => "BinaryElem128",
    "config" => "config_20",
    "n" => 2^20,
    "seed" => 0xDEAD_BEEF,
    "poly" => tou32s(poly),
    "initial_dims" => [config.initial_dims[1], config.initial_dims[2]],
    "dims_1" => [config.dims[1][1], config.dims[1][2]],
    "initial_k" => config.initial_k,
    "ks" => config.ks,
    "partial_evals_0" => to_json_128s(partial_evals_0),
    "queries_0" => queries_0,
    "alpha" => to_json_128(alpha),
    "opened_rows_0" => [tou32s(r) for r in opened_rows_0],
    "enforced_sum" => to_json_128(enforced_sum),
    "fold_challenges" => to_json_128s(all_fold_challenges),
    "full_transcript" => full_transcript,
    "transcript_len" => length(sumcheck_prover.transcript),
    "final_yr" => to_json_128s(yr),
    "initial_root" => collect(cm_0.root.root),
    "recursive_root_1" => collect(cm_1.root.root),
)

open(outfile, "w") do io
    JSON3.pretty(io, output)
end

println("Mixed-field test vectors written to: $outfile")
println("  transcript entries: $(length(sumcheck_prover.transcript))")
for (i, t) in enumerate(full_transcript)
    println("  transcript[$i]: ($(t[1]), $(t[2]), $(t[3]))")
end

#!/usr/bin/env julia
#
# Generate Ligerito sumcheck test vectors for cross-verification with Rust.
#
# Usage:
#   julia --project=<ligerito-impl>/Sumcheck scripts/generate_test_vectors.jl [outfile]

using JSON3

try
    using BinaryFields, MultilinearPoly
    using Sumcheck
catch
    @error "Modules not found. Run with: julia --project=<ligerito-impl>/Sumcheck"
    exit(1)
end

using Random

outfile = length(ARGS) >= 1 ? ARGS[1] : "/tmp/ligerito_test_vectors.json"

tou32(x::BinaryElem32) = x.poly.value
tou32s(v) = UInt32[tou32(x) for x in v]

const SEED = 0xBEEF_CAFE
T = BinaryElem32
const K = 8

rng = MersenneTwister(SEED)

f_evals = rand(rng, T, 2^K)
b1_evals = rand(rng, T, 2^K)
f = MultiLinearPoly(f_evals)
b1 = MultiLinearPoly(b1_evals)

h1 = sum(f.evals .* b1.evals)

challenges = rand(rng, T, K)

# Run the prover: K-1 folds, no glue.
prover, s1 = SumcheckProverInstance(f, b1, h1)

let
    for round in 1:(K-1)
        local ri = challenges[round]
        local si = fold!(prover, ri)
    end
end

full_transcript = [tou32s([t[1], t[2], t[3]]) for t in prover.transcript]
fold_rs = tou32s(challenges[1:K-1])

# Verify on the Julia side too.
verifier, g1 = SumcheckVerifierInstance(b1, h1, copy(prover.transcript))
let
    for round in 1:(K-1)
        local ri = challenges[round]
        local gi = fold!(verifier, ri)
    end
end
final_r = challenges[K]
all_rs = [challenges[i] for i in 1:K]
f_eval_at_point = partial_eval(f, all_rs).evals[1]
julia_verify_ok = verify(verifier, final_r, f_eval_at_point)
println("Julia verifier: ", julia_verify_ok ? "ACCEPTED" : "REJECTED")

output = Dict(
    "field" => "BinaryElem32",
    "k" => K,
    "glue_points" => Int[],
    "seed" => SEED,
    "f_evals" => tou32s(f_evals),
    "b1_evals" => tou32s(b1_evals),
    "h1" => tou32(h1),
    "basis_polys" => Dict{String,Any}(),
    "challenges" => tou32s(challenges),
    "fold_rs" => fold_rs,
    "full_transcript" => full_transcript,
    "prover_transcript_len" => length(prover.transcript),
    "final_r" => tou32(final_r),
    "f_eval_at_point" => tou32(f_eval_at_point),
    "julia_verify_ok" => julia_verify_ok,
)

open(outfile, "w") do io
    JSON3.pretty(io, output)
end

println("Test vectors written to: $outfile")
println("  k = $K, transcript entries: $(length(prover.transcript))")
println("  f_eval at full point: $(tou32(f_eval_at_point))")

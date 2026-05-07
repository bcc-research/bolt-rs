#!/usr/bin/env julia
#
# Cross-verification + benchmark: run the Julia Ligerito.jl recursive prover
# on config_20 and config_23, dump test vectors for Rust, and report timing.
#
# Usage:
#   julia --project=/tmp/Ligerito.jl scripts/cross_verify_recursive.jl [outfile]

using JSON3
using Ligerito
using BinaryFields, MultilinearPoly, BinaryReedSolomon, MerkleTree, Sumcheck, Random

outfile = length(ARGS) >= 1 ? ARGS[1] : "/tmp/ligerito_recursive_vectors.json"

tou32(x::BinaryElem32) = x.poly.value
tou32s(v) = UInt32[tou32(x) for x in v]

# Run the Julia prover on a given config and polynomial, measure time.
function run_julia_prover(config, poly, label, num_queries)
    println("=== Julia: $label ===")

    t0 = time()
    proof = Ligerito.prover(config, poly)
    elapsed = time() - t0

    println("  prover time: $(round(elapsed, digits=3)) s")
    println("  transcript entries: $(length(proof.sumcheck_transcript.tr))")
    println("  proof commitments: $(length(proof.recursive_commitments))")

    # Compute proof size
    elem_sz = 4  # BinaryElem32
    proof_size = 32  # initial root
    proof_size += sum(length(r) * elem_sz for r in proof.initial_ligero_proof.opened_rows)
    proof_size += sizeof(proof.initial_ligero_proof.merkle_proof)
    for rp in proof.recursive_proofs
        proof_size += 32  # root
        proof_size += sum(length(r) * elem_sz for r in rp.opened_rows)
        proof_size += sizeof(rp.merkle_proof)
    end
    proof_size += length(proof.final_ligero_proof.yr) * elem_sz
    proof_size += sum(length(r) * elem_sz for r in proof.final_ligero_proof.opened_rows)
    proof_size += sizeof(proof.final_ligero_proof.merkle_proof)
    proof_size += length(proof.sumcheck_transcript.tr) * 3 * elem_sz

    println("  proof size: $(proof_size) bytes ($(round(proof_size/1024, digits=2)) KB)")

    return (elapsed=elapsed, proof=proof, proof_size=proof_size)
end

# Config 20
println("\n--- Config 20 (2^20) ---")
T = BinaryElem32
U = BinaryElem32
config_20 = Ligerito.hardcoded_config_20(T, U)

rng = MersenneTwister(0xBEEF)
poly_20 = rand(rng, T, 2^20)

result_20 = run_julia_prover(config_20, poly_20, "config_20", 148)

# Config 23
println("\n--- Config 23 (2^23) ---")
config_23 = Ligerito.hardcoded_config_23(T, U)

rng = MersenneTwister(0xBEEF)
poly_23 = rand(rng, T, 2^23)

result_23 = run_julia_prover(config_23, poly_23, "config_23", 148)

# Dump test vectors: the sumcheck transcript entries are the core
# cross-verification data (field arithmetic must match).
output = Dict(
    "config_20" => Dict(
        "prover_time_s" => result_20.elapsed,
        "proof_size_bytes" => result_20.proof_size,
        "transcript" => [tou32s([t[1], t[2], t[3]]) for t in result_20.proof.sumcheck_transcript.tr],
        "transcript_len" => length(result_20.proof.sumcheck_transcript.tr),
        "initial_root" => collect(result_20.proof.initial_ligero_cm.root.root),
        "final_yr" => tou32s(result_20.proof.final_ligero_proof.yr),
        "num_recursive_commitments" => length(result_20.proof.recursive_commitments),
    ),
    "config_23" => Dict(
        "prover_time_s" => result_23.elapsed,
        "proof_size_bytes" => result_23.proof_size,
        "transcript" => [tou32s([t[1], t[2], t[3]]) for t in result_23.proof.sumcheck_transcript.tr],
        "transcript_len" => length(result_23.proof.sumcheck_transcript.tr),
        "initial_root" => collect(result_23.proof.initial_ligero_cm.root.root),
        "final_yr" => tou32s(result_23.proof.final_ligero_proof.yr),
        "num_recursive_commitments" => length(result_23.proof.recursive_commitments),
    ),
)

open(outfile, "w") do io
    JSON3.pretty(io, output)
end

println("\n--- Summary ---")
println("  config_20: Julia $(round(result_20.elapsed, digits=3))s, $(round(result_20.proof_size/1024, digits=2)) KB proof")
println("  config_23: Julia $(round(result_23.elapsed, digits=3))s, $(round(result_23.proof_size/1024, digits=2)) KB proof")
println("\nTest vectors written to: $outfile")
println("Now run: cargo test --release cross_verify_recursive -- --ignored --nocapture")

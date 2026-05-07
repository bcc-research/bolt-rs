# Benchmark Julia RAA to compare with Rust implementation
# Run with: julia -t 12 bench_julia_raa.jl

using Pkg
Pkg.activate("/home/kobigurk/dev/ligerito/ligerito-impl/RAA")
using RAA: permute_columns_simd!, parallel_cumsum_mat!, encode_simd!
using BinaryFields: BinaryElem32
using Random

# Use log_m=21 to fit in memory (2 GiB per matrix instead of 16 GiB)
log_m = 21
msg_len = 1 << log_m
log_n = 7
nrows = 1 << log_n
q = 4
ncols = msg_len * q

println("Julia RAA benchmark: nrows=$nrows, ncols=$ncols ($(round(nrows * ncols * 4 / 2^30, digits=1)) GiB)")
println("Threads: $(Threads.nthreads())")

# Allocate
mat = zeros(BinaryElem32, nrows, ncols)
for col in 1:msg_len
    for row in 1:nrows
        mat[row, col] = rand(BinaryElem32)
    end
end
temp = similar(mat)
pi1 = shuffle(1:ncols)
pi2 = shuffle(1:ncols)

# Warm up
permute_columns_simd!(temp, mat, pi1)
parallel_cumsum_mat!(temp)

println("\n--- separate permute + prefix_xor ---")
for i in 1:3
    mat_copy = copy(mat)
    t1 = time_ns()
    permute_columns_simd!(temp, mat_copy, pi1)
    t_perm = (time_ns() - t1) / 1e9

    t2 = time_ns()
    parallel_cumsum_mat!(temp)
    t_pxor = (time_ns() - t2) / 1e9

    println("  run $i: permute=$(round(t_perm, digits=3))s prefix_xor=$(round(t_pxor, digits=3))s total=$(round(t_perm + t_pxor, digits=3))s")
end

println("\n--- full encode_simd! ---")
for i in 1:3
    mat_copy = copy(mat)
    temp_copy = similar(mat)
    t0 = time_ns()
    # Suppress @time output from encode_simd!
    redirect_stdout(devnull) do
        encode_simd!(mat_copy, temp_copy, q, copy(pi1), copy(pi2))
    end
    t_enc = (time_ns() - t0) / 1e9
    println("  run $i: $(round(t_enc, digits=3))s")
end

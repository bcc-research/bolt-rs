# Test Vectors

Small test vectors (`ligerito_test_vectors.json`, `ligerito_recursive_vectors.json`) are included in the repo and used by default tests.

Large test vectors for full cross-verification against Julia are not included due to size (~40 MB). To generate them:

## Regenerate from Julia

Requires [Ligerito.jl](https://github.com/bcc-research/Ligerito.jl) at commit `9a0d3a3`:

```bash
git clone https://github.com/bcc-research/Ligerito.jl /tmp/Ligerito.jl
cd /tmp/Ligerito.jl && git checkout 9a0d3a3
cd /path/to/bolt-rs

# Recursive (T=U=BinaryElem32):
julia --project=/tmp/Ligerito.jl --threads=auto scripts/cross_verify_recursive_exact.jl
cp /tmp/ligerito_recursive_exact.json test_vectors/

# Mixed-field (T=BinaryElem32, U=BinaryElem128):
julia --project=/tmp/Ligerito.jl --threads=auto scripts/cross_verify_mixed_field.jl
cp /tmp/ligerito_mixed_field_vectors.json test_vectors/
```

## Running cross-verify tests

```bash
cargo test --features cross-verify
```

Without `--features cross-verify`, cross-verification tests are skipped. All other tests (106 total) run without the large vectors.

use bolt_rs::binary_fields::{BinaryElem, BinaryElem128, BinaryElem32, BinaryElem8};
use bolt_rs::expander::ExpanderMatrix;
use bolt_rs::extension_fields::{get_isomorphism, ConwayGf8, Gf2p32Direct};
use bolt_rs::fft::{compute_twiddles, fft};
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::reed_solomon::reed_solomon;
use bolt_rs::reed_solomon::ReedSolomonEncoding;
use bolt_rs::sketch_code::{
    encode_poly_matrix_merkle, encode_poly_matrix_merkle_with_hasher, encode_poly_matrix_opt_8,
    encode_poly_matrix_rs_with_params, poly_to_col_major_mat_transposed, sketch_code_opt_8,
    sketch_code_opt_8_with_degree,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rand::RngExt;
use std::hint::black_box;

fn bench_field_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("field_operations");
    let mut rng = rand::rng();

    group.bench_function("BinaryElem32/mul", |b| {
        let a: BinaryElem32 = rng.random();
        let x: BinaryElem32 = rng.random();
        b.iter(|| black_box(a) * black_box(x))
    });

    group.bench_function("BinaryElem32/add", |b| {
        let a: BinaryElem32 = rng.random();
        let x: BinaryElem32 = rng.random();
        b.iter(|| black_box(a) + black_box(x))
    });

    group.bench_function("BinaryElem32/inv", |b| {
        let a: BinaryElem32 = loop {
            let v: BinaryElem32 = rng.random();
            if v != BinaryElem32::zero() {
                break v;
            }
        };
        b.iter(|| black_box(a).inv())
    });

    group.bench_function("BinaryElem128/mul", |b| {
        let a: BinaryElem128 = rng.random();
        let x: BinaryElem128 = rng.random();
        b.iter(|| black_box(a) * black_box(x))
    });

    group.bench_function("BinaryElem128/add", |b| {
        let a: BinaryElem128 = rng.random();
        let x: BinaryElem128 = rng.random();
        b.iter(|| black_box(a) + black_box(x))
    });

    group.bench_function("BinaryElem128/inv", |b| {
        let a: BinaryElem128 = loop {
            let v: BinaryElem128 = rng.random();
            if v != BinaryElem128::zero() {
                break v;
            }
        };
        b.iter(|| black_box(a).inv())
    });

    group.bench_function("Gf2p32Direct/mul", |b| {
        let a = Gf2p32Direct::from_u32(rng.random());
        let x = Gf2p32Direct::from_u32(rng.random());
        b.iter(|| black_box(a).mul(black_box(x), [1, 1, 0, 0]))
    });

    group.bench_function("Gf2p32Direct/mul_x4_x_1", |b| {
        let a = Gf2p32Direct::from_u32(rng.random());
        let x = Gf2p32Direct::from_u32(rng.random());
        b.iter(|| black_box(a).mul_x4_x_1(black_box(x)))
    });

    group.bench_function("Gf2p32Direct/add", |b| {
        let a = Gf2p32Direct::from_u32(rng.random());
        let x = Gf2p32Direct::from_u32(rng.random());
        b.iter(|| black_box(a).add(black_box(x)))
    });

    group.finish();
}

fn bench_fft(c: &mut Criterion) {
    let mut group = c.benchmark_group("fft");
    group.sample_size(10);
    let mut rng = rand::rng();

    for log_n in [10, 12, 14, 16, 18, 20] {
        let n = 1 << log_n;
        let twiddles = compute_twiddles::<BinaryElem32>(log_n, BinaryElem32::zero());
        let v: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        group.bench_with_input(
            BenchmarkId::new("BinaryElem32/serial", log_n),
            &log_n,
            |b, _| {
                let mut v_copy = v.clone();
                b.iter(|| {
                    v_copy.copy_from_slice(&v);
                    fft(black_box(&mut v_copy), black_box(&twiddles), false)
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("BinaryElem32/parallel", log_n),
            &log_n,
            |b, _| {
                let mut v_copy = v.clone();
                b.iter(|| {
                    v_copy.copy_from_slice(&v);
                    fft(black_box(&mut v_copy), black_box(&twiddles), true)
                })
            },
        );
    }

    for log_n in [22, 24, 26] {
        let n = 1 << log_n;
        let twiddles = compute_twiddles::<BinaryElem32>(log_n, BinaryElem32::zero());
        let v: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        group.bench_with_input(
            BenchmarkId::new("BinaryElem32/parallel", log_n),
            &log_n,
            |b, _| {
                let mut v_copy = v.clone();
                b.iter(|| {
                    v_copy.copy_from_slice(&v);
                    fft(black_box(&mut v_copy), black_box(&twiddles), true)
                })
            },
        );
    }

    for log_n in [10, 12, 14, 16] {
        let n = 1 << log_n;
        let twiddles = compute_twiddles::<BinaryElem128>(log_n, BinaryElem128::zero());
        let v: Vec<BinaryElem128> = (0..n).map(|_| rng.random()).collect();

        group.bench_with_input(
            BenchmarkId::new("BinaryElem128/serial", log_n),
            &log_n,
            |b, _| {
                let mut v_copy = v.clone();
                b.iter(|| {
                    v_copy.copy_from_slice(&v);
                    fft(black_box(&mut v_copy), black_box(&twiddles), false)
                })
            },
        );
    }

    group.finish();
}

fn bench_reed_solomon(c: &mut Criterion) {
    let mut group = c.benchmark_group("reed_solomon");
    group.sample_size(10);
    let mut rng = rand::rng();

    for (log_msg, log_block) in [
        (10, 12),
        (12, 14),
        (14, 16),
        (16, 18),
        (18, 20),
        (20, 22),
        (22, 24),
        (24, 26),
    ] {
        let msg_len = 1 << log_msg;
        let block_len = 1 << log_block;
        let rs = reed_solomon::<BinaryElem32>(msg_len, block_len);
        let msg: Vec<BinaryElem32> = (0..msg_len).map(|_| rng.random()).collect();

        group.bench_with_input(
            BenchmarkId::new("encode", format!("{}/{}", log_msg, log_block)),
            &(log_msg, log_block),
            |b, _| b.iter(|| rs.encode(black_box(&msg))),
        );
    }

    group.finish();
}

// --- Expander-only benchmarks ---

/// Expander degrees to benchmark. Change this to benchmark different degrees.
const BENCH_DEGREES: &[usize] = &[8];

fn bench_expander_only(c: &mut Criterion) {
    let mut group = c.benchmark_group("expander_only");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let expander_compression = 8;

    for &degree in BENCH_DEGREES {
        let label = format!("d={}", degree);

        // CPU 8-bit IP
        {
            let data8: std::sync::OnceLock<(
                ExpanderMatrix<BinaryElem8>,
                ColMajorMatrix<BinaryElem32>,
            )> = std::sync::OnceLock::new();
            let get_data8 = || {
                data8.get_or_init(|| {
                    let mut rng = rand::rng();
                    let (expander, _rs) =
                        sketch_code_opt_8_with_degree(m, expander_compression, degree);
                    let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
                    let mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);
                    (expander, mat)
                })
            };
            group.bench_function(BenchmarkId::new("cpu_ip_exp8", &label), |b| {
                let (expander, mat) = get_data8();
                b.iter_batched_ref(
                    || mat.clone(),
                    |mat_copy| {
                        expander.encode_matrix_inner_product_deferred_opt_8(black_box(mat_copy))
                    },
                    criterion::BatchSize::LargeInput,
                );
            });

            // Metal 8-bit IP
            #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
            {
                let (expander, mat) = get_data8();
                let nibble_lut = bolt_rs::metal_gpu::build_nibble_lut_8();
                let csr = bolt_rs::metal_gpu::CsrConstraints8::from_expander(expander);
                let ctx = bolt_rs::metal_gpu::MetalContext::get();
                let num_constraints = expander.num_constraints();
                let ws = ctx.prepare_workspace_8(&csr, &nibble_lut, n as u32, num_constraints, 4);

                group.bench_function(BenchmarkId::new("metal_ip_exp8", &label), |b| {
                    b.iter_batched_ref(
                        || mat.clone(),
                        |mat_copy| {
                            expander.encode_matrix_inner_product_metal_8(
                                black_box(mat_copy),
                                &ws,
                                4,
                            )
                        },
                        criterion::BatchSize::LargeInput,
                    );
                });
            }
        }
    }

    group.finish();
}

// --- E2E benchmarks (expander + RS + Merkle) ---

fn bench_e2e(c: &mut Criterion) {
    let mut group = c.benchmark_group("e2e");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let expander_compression = 8;

    for &degree in BENCH_DEGREES {
        let label = format!("d={}", degree);

        // E2E CPU 8-bit IP
        {
            type SketchData8 = (
                ExpanderMatrix<BinaryElem8>,
                bolt_rs::reed_solomon::ReedSolomonEncoding<BinaryElem32>,
                ColMajorMatrix<BinaryElem32>,
            );
            let data8: std::sync::OnceLock<SketchData8> = std::sync::OnceLock::new();
            let get_data8 = || {
                data8.get_or_init(|| {
                    let mut rng = rand::rng();
                    let (expander, rs) = sketch_code_opt_8(m, expander_compression);
                    let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
                    let mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);
                    (expander, rs, mat)
                })
            };
            group.bench_function(BenchmarkId::new("e2e_cpu_ip_exp8", &label), |b| {
                let (expander, rs, mat) = get_data8();
                let row_nnz = expander.avg_row_weight();
                let col_nnz = expander.avg_col_weight();
                b.iter_batched_ref(
                    || mat.clone(),
                    |mat_copy| {
                        let t0 = std::time::Instant::now();
                        expander.encode_matrix_inner_product_deferred_opt_8(black_box(mat_copy));
                        let t_exp = t0.elapsed();

                        let t1 = std::time::Instant::now();
                        encode_poly_matrix_rs_with_params(black_box(mat_copy), expander.msg_len, expander.num_constraints(), black_box(rs));
                        let t_rs = t1.elapsed();

                        let t2 = std::time::Instant::now();
                        let tree = encode_poly_matrix_merkle(black_box(mat_copy));
                        let t_merkle = t2.elapsed();

                        eprintln!(
                            "[e2e_cpu_ip_exp8 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
                            degree, log_m, log_n, row_nnz, col_nnz, t_exp, t_rs, t_merkle, t0.elapsed()
                        );
                        tree
                    },
                    criterion::BatchSize::LargeInput,
                );
            });

            // E2E Metal 8-bit IP
            #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
            {
                let (expander, rs, mat) = get_data8();
                let nibble_lut = bolt_rs::metal_gpu::build_nibble_lut_8();
                let csr = bolt_rs::metal_gpu::CsrConstraints8::from_expander(expander);
                let ctx = bolt_rs::metal_gpu::MetalContext::get();
                let num_constraints = expander.num_constraints();
                let ws = ctx.prepare_workspace_8(&csr, &nibble_lut, n as u32, num_constraints, 4);

                let row_nnz_metal = expander.avg_row_weight();
                let col_nnz_metal = expander.avg_col_weight();
                group.bench_function(BenchmarkId::new("e2e_metal_ip_exp8", &label), |b| {
                    b.iter_batched_ref(
                        || mat.clone(),
                        |mat_copy| {
                            let t0 = std::time::Instant::now();
                            expander.encode_matrix_inner_product_metal_8(black_box(mat_copy), &ws, 4);
                            let t_exp = t0.elapsed();

                            let t1 = std::time::Instant::now();
                            encode_poly_matrix_rs_with_params(black_box(mat_copy), expander.msg_len, expander.num_constraints(), black_box(rs));
                            let t_rs = t1.elapsed();

                            let t2 = std::time::Instant::now();
                            let tree = encode_poly_matrix_merkle(black_box(mat_copy));
                            let t_merkle = t2.elapsed();

                            eprintln!(
                                "[e2e_metal_ip_exp8 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
                                degree, log_m, log_n, row_nnz_metal, col_nnz_metal, t_exp, t_rs, t_merkle, t0.elapsed()
                            );
                            tree
                        },
                        criterion::BatchSize::LargeInput,
                    );
                });
            }
        }
    }

    group.finish();
}

fn bench_merkle_hasher(c: &mut Criterion) {
    use bolt_rs::merkle_tree::Blake3Hasher;

    let mut group = c.benchmark_group("merkle_hasher");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let expander_compression = 8;

    // Build a fully-encoded matrix (expander + RS done) so we benchmark just the Merkle step
    let data: std::sync::OnceLock<ColMajorMatrix<BinaryElem32>> = std::sync::OnceLock::new();
    let get_mat = || {
        data.get_or_init(|| {
            let mut rng = rand::rng();
            let (expander, rs) = sketch_code_opt_8(m, expander_compression);
            let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
            let mut mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);
            expander.encode_matrix_inner_product_deferred_opt_8(&mut mat);
            encode_poly_matrix_rs_with_params(
                &mut mat,
                expander.msg_len,
                expander.num_constraints(),
                &rs,
            );
            mat
        })
    };
    group.bench_function("sha256", |b| {
        let mat = get_mat();
        b.iter(|| encode_poly_matrix_merkle::<BinaryElem32>(black_box(mat)))
    });

    group.bench_function("blake3", |b| {
        let mat = get_mat();
        b.iter(|| {
            encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Blake3Hasher>(black_box(mat))
        })
    });

    group.finish();
}

fn bench_bolt_iso(c: &mut Criterion) {
    let mut group = c.benchmark_group("bolt_iso");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    type IsoData = (
        ExpanderMatrix<ConwayGf8>,
        ReedSolomonEncoding<BinaryElem32>,
        ColMajorMatrix<Gf2p32Direct>,
    );
    let data: std::sync::OnceLock<IsoData> = std::sync::OnceLock::new();
    let get_data = || {
        data.get_or_init(|| {
            let mut rng = rand::rng();
            let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
            let num_constraints = expander.num_constraints();
            let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, num_constraints * 2);
            let total_cols = m + num_constraints * 2;
            let mut mat = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
            for col in 0..m {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            (expander, rs, mat)
        })
    };

    group.bench_function("e2e_bolt_iso", |b| {
        let (expander, rs, mat) = get_data();
        let iso = get_isomorphism();
        let num_constraints = expander.num_constraints();
        let rs_block_len = num_constraints * 2;
        b.iter_batched_ref(
            || mat.clone(),
            |mat_copy| {
                let t0 = std::time::Instant::now();

                // Conway expander
                expander.encode_matrix_conway(black_box(mat_copy));
                let t_exp = t0.elapsed();

                // Transmute to BinaryElem32 (zero-cost), then iso parity columns
                let conway_data = std::mem::replace(mat_copy, ColMajorMatrix::<Gf2p32Direct>::zeros(0, 0)).into_vec();
                let bf32_data: Vec<BinaryElem32> = unsafe {
                    let mut v = std::mem::ManuallyDrop::new(conway_data);
                    Vec::from_raw_parts(v.as_mut_ptr() as *mut BinaryElem32, v.len(), v.capacity())
                };
                let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::from_vec(bf32_data, n, m + rs_block_len);
                {
                    let slice = mat_bf32.as_mut_slice();
                    let start = m * n;
                    let end = (m + num_constraints) * n;
                    let raw: &mut [u32] = unsafe {
                        std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
                    };
                    iso.inv_lut.apply_slice_parallel(raw);
                }
                let t_iso_fwd = t0.elapsed();

                // RS in BinaryElem32
                encode_poly_matrix_rs_with_params(black_box(&mut mat_bf32), m, num_constraints, black_box(rs));
                let t_rs = t0.elapsed();

                // Iso back, then transmute to Conway
                {
                    let slice = mat_bf32.as_mut_slice();
                    let start = m * n;
                    let end = (m + rs_block_len) * n;
                    let raw: &mut [u32] = unsafe {
                        std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
                    };
                    iso.fwd_lut.apply_slice_parallel(raw);
                }
                let t_iso_back = t0.elapsed();

                let bf32_data = mat_bf32.into_vec();
                let conway_data: Vec<Gf2p32Direct> = unsafe {
                    let mut v = std::mem::ManuallyDrop::new(bf32_data);
                    Vec::from_raw_parts(v.as_mut_ptr() as *mut Gf2p32Direct, v.len(), v.capacity())
                };
                *mat_copy = ColMajorMatrix::<Gf2p32Direct>::from_vec(conway_data, n, m + rs_block_len);

                // Merkle
                let tree = encode_poly_matrix_merkle(black_box(mat_copy));
                let t_total = t0.elapsed();

                eprintln!(
                    "[e2e_bolt_iso d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  iso→: {:.2?}  rs: {:.2?}  iso←: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
                    degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
                    t_exp, t_iso_fwd - t_exp, t_rs - t_iso_fwd, t_iso_back - t_rs, t_total - t_iso_back, t_total
                );
                tree
            },
            criterion::BatchSize::LargeInput,
        );
    });

    group.finish();
}

fn bench_bolt32_with_degree(c: &mut Criterion, group_name: &'static str, degree: usize) {
    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;

    let data: std::sync::OnceLock<(
        ExpanderMatrix<BinaryElem32>,
        ReedSolomonEncoding<BinaryElem32>,
        ColMajorMatrix<BinaryElem32>,
    )> = std::sync::OnceLock::new();
    let get_data = || {
        data.get_or_init(|| {
            let mut rng = rand::rng();
            let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
            let num_constraints = expander.num_constraints();
            let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, num_constraints * 2);
            let total_cols = m + num_constraints * 2;
            let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
            for col in 0..m {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            (expander, rs, mat)
        })
    };

    group.bench_function(format!("e2e_bolt32_d{}", degree), |b| {
        let (expander, rs, mat) = get_data();
        let num_constraints = expander.num_constraints();
        b.iter_batched_ref(
            || mat.clone(),
            |mat_copy| {
                let t0 = std::time::Instant::now();

                expander.encode_matrix_inner_product_deferred_32(black_box(mat_copy));
                let t_exp = t0.elapsed();

                encode_poly_matrix_rs_with_params(black_box(mat_copy), m, num_constraints, black_box(rs));
                let t_rs = t0.elapsed();

                let tree = encode_poly_matrix_merkle(black_box(mat_copy));
                let t_total = t0.elapsed();

                eprintln!(
                    "[e2e_bolt32 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
                    degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
                    t_exp, t_rs - t_exp, t_total - t_rs, t_total
                );
                tree
            },
            criterion::BatchSize::LargeInput,
        );
    });

    group.finish();
}

fn bench_bolt32(c: &mut Criterion) {
    bench_bolt32_with_degree(c, "bolt32", 16);
}
fn bench_bolt32_d8(c: &mut Criterion) {
    bench_bolt32_with_degree(c, "bolt32_d8", 8);
}
fn bench_bolt32_d12(c: &mut Criterion) {
    bench_bolt32_with_degree(c, "bolt32_d12", 12);
}

fn bench_e2e_naive(c: &mut Criterion) {
    let mut group = c.benchmark_group("e2e_naive");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let expander_compression = 8;

    for &degree in BENCH_DEGREES {
        let label = format!("d={}", degree);

        // E2E Naive IP (8-bit coefficients)
        {
            type SketchData8 = (
                ExpanderMatrix<BinaryElem8>,
                bolt_rs::reed_solomon::ReedSolomonEncoding<BinaryElem32>,
                ColMajorMatrix<BinaryElem32>,
            );
            let data8: std::sync::OnceLock<SketchData8> = std::sync::OnceLock::new();
            let get_data8 = || {
                data8.get_or_init(|| {
                    let mut rng = rand::rng();
                    let (expander, rs) = sketch_code_opt_8(m, expander_compression);
                    let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
                    let mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);
                    (expander, rs, mat)
                })
            };
            group.bench_function(BenchmarkId::new("e2e_naive_ip_exp8", &label), |b| {
                let (expander, rs, mat) = get_data8();
                b.iter_batched_ref(
                    || mat.clone(),
                    |mat_copy| {
                        let t0 = std::time::Instant::now();
                        expander.encode_matrix_inner_product_naive(black_box(mat_copy));
                        let t_exp = t0.elapsed();

                        let t1 = std::time::Instant::now();
                        encode_poly_matrix_rs_with_params(black_box(mat_copy), expander.msg_len, expander.num_constraints(), black_box(rs));
                        let t_rs = t1.elapsed();

                        let t2 = std::time::Instant::now();
                        let tree = encode_poly_matrix_merkle(black_box(mat_copy));
                        let t_merkle = t2.elapsed();

                        eprintln!(
                            "[e2e_naive_ip_exp8 d={} m=2^{} n=2^{}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
                            degree, log_m, log_n, t_exp, t_rs, t_merkle, t0.elapsed()
                        );
                        tree
                    },
                    criterion::BatchSize::LargeInput,
                );
            });
        }
    }

    group.finish();
}

fn bench_sketch_code_api(c: &mut Criterion) {
    let mut group = c.benchmark_group("sketch_code_api");
    group.sample_size(10);

    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let expander_compression = 8;

    type SketchData = (
        ExpanderMatrix<BinaryElem8>,
        bolt_rs::reed_solomon::ReedSolomonEncoding<BinaryElem32>,
        ColMajorMatrix<BinaryElem32>,
    );
    let data: std::sync::OnceLock<SketchData> = std::sync::OnceLock::new();
    let get_data = || {
        data.get_or_init(|| {
            let mut rng = rand::rng();
            let (expander, rs) = sketch_code_opt_8(m, expander_compression);
            let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
            let mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);
            (expander, rs, mat)
        })
    };
    group.bench_function("encode_poly_matrix_opt_8", |b| {
        let (expander, rs, mat) = get_data();
        b.iter_batched_ref(
            || mat.clone(),
            |mat_copy| {
                encode_poly_matrix_opt_8(black_box(mat_copy), black_box(expander), black_box(rs))
            },
            criterion::BatchSize::LargeInput,
        );
    });

    group.finish();
}

fn bench_interleaved_rs(c: &mut Criterion) {
    let mut group = c.benchmark_group("interleaved_rs");
    group.sample_size(10);

    let log_msg = 23; // 2^23 message per row (2^30 total with 128 rows)
    let log_block = 24; // 2^24 block per row (rate 1/2)
    let n_rows = 1usize << 7; // 128-way interleaving
    let msg_len = 1usize << log_msg;
    let block_len = 1usize << log_block;

    let rs = reed_solomon::<BinaryElem32>(msg_len, block_len);

    // Build a column-major matrix: n_rows rows × block_len columns
    // Fill first msg_len columns with random data
    let base_mat: std::sync::OnceLock<ColMajorMatrix<BinaryElem32>> = std::sync::OnceLock::new();
    let get_mat = || {
        base_mat.get_or_init(|| {
            let mut rng = rand::rng();
            let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
            for col in 0..msg_len {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            mat
        })
    };
    // RS + Merkle benchmark (RS time reported separately via eprintln)
    group.bench_function(
        BenchmarkId::new(
            "rs_and_merkle",
            format!("msg=2^{}_block=2^{}_rows={}", log_msg, log_block, n_rows),
        ),
        |b| {
            let mat = get_mat();
            b.iter_batched_ref(
                || mat.clone(),
                |mat_copy| {
                    let t0 = std::time::Instant::now();
                    // Unified: same grouped gather/encode/scatter as bolt RS.
                    // msg_start=0 → gather from columns [0..msg_len], scatter to [0..block_len].
                    encode_poly_matrix_rs_with_params(black_box(mat_copy), 0, msg_len, black_box(&rs));
                    let t_rs = t0.elapsed();

                    let t1 = std::time::Instant::now();
                    let tree = encode_poly_matrix_merkle(black_box(&*mat_copy));
                    let t_merkle = t1.elapsed();

                    eprintln!(
                        "[interleaved_rs msg=2^{} block=2^{} rows={}] rs: {:.2?}  merkle: {:.2?}  total: {:.2?}",
                        log_msg, log_block, n_rows, t_rs, t_merkle, t0.elapsed()
                    );
                    tree
                },
                criterion::BatchSize::LargeInput,
            );
        },
    );

    group.finish();
}

// --- RAA benchmarks ---

fn bench_raa(c: &mut Criterion) {
    use bolt_rs::raa::{raa_encode_auto, random_permutation};

    let mut group = c.benchmark_group("raa");
    group.sample_size(10);

    // 2^30 total message elements (m=2^23, n=2^7) and 2^29 (m=2^22, n=2^7)
    for &(log_m, log_n) in &[(23usize, 7usize), (22, 7)] {
        let msg_len: usize = 1 << log_m;
        let nrows: usize = 1 << log_n;
        let q = 4;
        let ncols = msg_len * q;

        let mut rng = rand::rng();
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        for col in 0..msg_len {
            for v in mat.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }
        let pi1 = random_permutation(ncols, &mut rng);
        let pi2 = random_permutation(ncols, &mut rng);

        // Warmup (auto-selects out-of-place or in-place based on available RAM)
        raa_encode_auto(&mut mat, msg_len, q, &pi1, &pi2);

        group.bench_function(
            BenchmarkId::new("e2e_encode", format!("m=2^{}_n=2^{}_q={}", log_m, log_n, q)),
            |b| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        for col in 0..msg_len {
                            for v in mat.column_mut(col).iter_mut() {
                                *v = rng.random();
                            }
                        }
                        let start = std::time::Instant::now();
                        raa_encode_auto(
                            black_box(&mut mat),
                            msg_len,
                            q,
                            black_box(&pi1),
                            black_box(&pi2),
                        );
                        total += start.elapsed();
                    }
                    total
                });
            },
        );

        group.bench_function(
            BenchmarkId::new("e2e_encode_merkle", format!("m=2^{}_n=2^{}_q={}", log_m, log_n, q)),
            |b| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        for col in 0..msg_len {
                            for v in mat.column_mut(col).iter_mut() {
                                *v = rng.random();
                            }
                        }
                        let start = std::time::Instant::now();
                        raa_encode_auto(
                            black_box(&mut mat),
                            msg_len, q, black_box(&pi1), black_box(&pi2),
                        );
                        let t_enc = start.elapsed();
                        let t1 = std::time::Instant::now();
                        let _tree = encode_poly_matrix_merkle(black_box(&mat));
                        let t_merkle = t1.elapsed();
                        eprintln!(
                            "[raa m=2^{} n=2^{} q={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
                            log_m, log_n, q, t_enc, t_merkle, start.elapsed()
                        );
                        total += start.elapsed();
                    }
                    total
                });
            },
        );
    }

    group.finish();
}

// --- Brakedown benchmarks ---

fn bench_brakedown(c: &mut Criterion) {
    use bolt_rs::brakedown::{BrakedownEncoder, BrakedownParams};

    let mut group = c.benchmark_group("brakedown");
    group.sample_size(10);

    let n0 = 64;

    // Table 2 from ePrint 2023/769, worst delta (highest rate, fastest)
    let params_delta_002 = BrakedownParams {
        alpha: 0.11,
        r: 1.0 / 0.704, // rho=0.704
        c: 8,
        d: 21,
        n0,
    };

    // Table 2, best delta (strongest distance, slowest)
    let params_delta_007 = BrakedownParams {
        alpha: 0.238,
        r: 1.0 / 0.581, // rho=0.581
        c: 13,
        d: 14,
        n0,
    };

    // 2^30 total field elements: 2^18×2^12 and 2^7×2^23 (wide, like Bolt shape)
    for (log_n, log_m, params, delta_label) in [
        (9, 21, &params_delta_002, "delta=0.02"), // optimal proof size: 54.8 MB
        (10, 20, &params_delta_007, "delta=0.07"), // optimal proof size: 28.8 MB
        (7, 23, &params_delta_002, "delta=0.02"),
        (7, 23, &params_delta_007, "delta=0.07"),
    ] {
        let nrows: usize = 1 << log_n;
        let msg_len: usize = 1 << log_m;

        {
            let mut rng = rand::rng();
            let encoder = BrakedownEncoder::new(params.clone(), msg_len);
            let cw_len = encoder.codeword_len();
            let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);

            for col in 0..msg_len {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            encoder.encode(&mut mat);

            let label = format!("n=2^{}_m=2^{}_{}", log_n, log_m, delta_label);
            group.bench_function(BenchmarkId::new("encode", &label), |b| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        for col in 0..msg_len {
                            for v in mat.column_mut(col).iter_mut() {
                                *v = rng.random();
                            }
                        }
                        let start = std::time::Instant::now();
                        encoder.encode(black_box(&mut mat));
                        total += start.elapsed();
                    }
                    total
                });
            });

            // Encode + Merkle tree
            let merkle_label = format!("n=2^{}_m=2^{}_{}", log_n, log_m, delta_label);
            group.bench_function(BenchmarkId::new("encode_merkle", &merkle_label), |b| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        for col in 0..msg_len {
                            for v in mat.column_mut(col).iter_mut() {
                                *v = rng.random();
                            }
                        }
                        let start = std::time::Instant::now();
                        encoder.encode(black_box(&mut mat));
                        let t_enc = start.elapsed();
                        let t1 = std::time::Instant::now();
                        let _tree = encode_poly_matrix_merkle(black_box(&mat));
                        let t_merkle = t1.elapsed();
                        eprintln!(
                            "[brakedown n=2^{} m=2^{} {} no_pf alpha={} rho={:.3} c={} d={} n0={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
                            log_n, log_m, delta_label,
                            params.alpha, 1.0/params.r, params.c, params.d, params.n0,
                            t_enc, t_merkle, start.elapsed()
                        );
                        total += start.elapsed();
                    }
                    total
                });
            });
        }
    }

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).warm_up_time(std::time::Duration::from_secs(1)).measurement_time(std::time::Duration::from_secs(1)).without_plots().nresamples(1000);
    targets =
        bench_field_operations,
        bench_fft,
        bench_reed_solomon,
        bench_expander_only,
        bench_e2e,
        bench_bolt_iso,
        bench_bolt32,
        bench_bolt32_d8,
        bench_bolt32_d12,
        bench_e2e_naive,
        bench_sketch_code_api,
        bench_raa,
        bench_merkle_hasher,
        bench_interleaved_rs,
}
criterion_group! {
    name = benches_brakedown;
    config = Criterion::default().sample_size(10).warm_up_time(std::time::Duration::from_secs(1)).measurement_time(std::time::Duration::from_secs(1)).without_plots().nresamples(1000);
    targets = bench_brakedown
}
criterion_main!(benches, benches_brakedown);

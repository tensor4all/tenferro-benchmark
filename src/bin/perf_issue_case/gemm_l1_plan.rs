//! tenferro-rs #2764 / #2979 / #2964 / #2922 (tenferro-benchmark #589):
//! serial rank-2 CPU GEMM in f32/c32 through the L1 plan table and direct faer
//! replay via `dot_general_read_into` into a caller-owned output.

use num_complex::Complex32;

use super::*;

fn complex32_values(n: usize, seed: u64) -> Vec<Complex32> {
    let re = values_f32(n, seed);
    let im = values_f32(n, seed + 1);
    re.into_iter()
        .zip(im)
        .map(|(r, i)| Complex32::new(r, i))
        .collect()
}

pub(crate) fn run(params: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let n = param_usize(params, "n")?;
    let dtype = param_str(params, "dtype")?;
    let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    let cfg = matmul_config(&[1], &[0]);
    let probes: Vec<(usize, usize)> = if n <= 16 {
        (0..n).flat_map(|j| (0..n).map(move |i| (i, j))).collect()
    } else {
        (0..64).map(|t| ((t * 37) % n, (t * 91) % n)).collect()
    };

    let (a, b, mut c, expected, elem_bytes, flops_factor) = match dtype {
        "f32" => {
            let av = values_f32(n * n, 2764);
            let bv = values_f32(n * n, 2765);
            let expected: Vec<Complex64> = probes
                .iter()
                .map(|&(i, j)| {
                    let sum: f64 = (0..n)
                        .map(|k| av[i + k * n] as f64 * bv[k + j * n] as f64)
                        .sum();
                    Complex64::new(sum, 0.0)
                })
                .collect();
            (
                Tensor::from_vec_col_major(vec![n, n], av)?,
                Tensor::from_vec_col_major(vec![n, n], bv)?,
                Tensor::from_vec_col_major(vec![n, n], vec![0.0f32; n * n])?,
                expected,
                4usize,
                2usize,
            )
        }
        "c32" => {
            let av = complex32_values(n * n, 2764);
            let bv = complex32_values(n * n, 2766);
            let expected: Vec<Complex64> = probes
                .iter()
                .map(|&(i, j)| {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for k in 0..n {
                        let lhs = av[i + k * n];
                        let rhs = bv[k + j * n];
                        sum += Complex64::new(lhs.re as f64, lhs.im as f64)
                            * Complex64::new(rhs.re as f64, rhs.im as f64);
                    }
                    sum
                })
                .collect();
            (
                Tensor::from_vec_col_major(vec![n, n], av)?,
                Tensor::from_vec_col_major(vec![n, n], bv)?,
                Tensor::from_vec_col_major(vec![n, n], vec![Complex32::new(0.0, 0.0); n * n])?,
                expected,
                8usize,
                8usize,
            )
        }
        _ => return Err(format!("unsupported gemm_l1_plan dtype {dtype}").into()),
    };

    let (error, measurement) =
        backend.with_backend_session(|s| -> Result<(f64, Measurement)> {
            // Prime and verify the caller-owned destination before starting any clock.
            s.dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &cfg,
                TensorWrite::from_tensor(&mut c),
            )?;
            let mut worst = 0.0f64;
            for (&(i, j), &exp) in probes.iter().zip(&expected) {
                let got = match dtype {
                    "f32" => Complex64::new(c.as_slice::<f32>()?[i + j * n] as f64, 0.0),
                    "c32" => {
                        let v = c.as_slice::<Complex32>()?[i + j * n];
                        Complex64::new(v.re as f64, v.im as f64)
                    }
                    _ => unreachable!(),
                };
                worst = worst.max(rel_error_c64(got, exp));
            }
            let error = check_tol(worst, 1e-4, "gemm_l1_plan")?;

            let measurement = measure_batches(timing, n * n * elem_bytes, |iterations| {
                let start = Instant::now();
                for _ in 0..iterations {
                    s.dot_general_read_into(
                        TensorRead::from_tensor(&a),
                        TensorRead::from_tensor(&b),
                        &cfg,
                        TensorWrite::from_tensor(&mut c),
                    )?;
                }
                let elapsed = start.elapsed().as_nanos();
                black_box(&c);
                Ok(elapsed)
            })?;
            Ok((error, measurement))
        })??;

    Ok(CaseOutcome {
        max_rel_error: error,
        measurement: Some(measurement),
        timer: vec!["dot_general_read_into into a reused caller-owned output"],
        outside_timer: vec![
            "engine_construction (CpuEngine::with_threads)",
            "input_and_output_construction",
            "session_entry_exit",
            "plan_priming_and_correctness_check",
        ],
        extra: json!({
            "n": n,
            "dtype": dtype,
            "flops_per_op": flops_factor * n * n * n,
        }),
    })
}

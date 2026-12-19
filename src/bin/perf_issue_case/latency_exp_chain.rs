//! Fixed cpu/latency case (tenferro-benchmark#614, tenferro-rs#2775/#3082).
//!
//! One process measures one arm at one thread count and one chain length N on
//! f32 `[2,2]` `exp`: direct, eager untracked, or eager tracked with backward.
//! Per-op time is the slope between N = 10 and N = 100.

use super::*;
use tenferro_ad::EagerSession;
use tenferro_tensor::{TensorAnalytic, TensorRead};

const INPUT: [f32; 4] = [0.1, 0.2, 0.3, 0.4];

fn check_exp(values: &[f32]) -> Result<f64> {
    if values.len() != INPUT.len() {
        return Err("latency_exp_chain: wrong output length".into());
    }
    let mut worst = 0.0f64;
    for (got, input) in values.iter().zip(INPUT) {
        let expected = (input as f64).exp();
        worst = worst.max(rel_error(*got as f64, expected));
    }
    check_tol(worst, 1e-6, "single-step f32 exp")
}

fn check_grad(values: &[f32]) -> Result<f64> {
    if values.len() != INPUT.len() {
        return Err("latency_exp_chain: wrong gradient length".into());
    }
    let mut worst = 0.0f64;
    for (got, input) in values.iter().zip(INPUT) {
        let expected = (input as f64).exp();
        worst = worst.max(rel_error(*got as f64, expected));
    }
    check_tol(worst, 1e-6, "single-step exp backward gradient")
}

fn input_tensor() -> Result<Tensor> {
    Ok(Tensor::from_vec_col_major(vec![2, 2], INPUT.to_vec())?)
}

fn build_engine(threads: usize) -> Result<tenferro_cpu::CpuEngine> {
    if threads <= 1 {
        Ok(tenferro_cpu::CpuEngine::serial())
    } else {
        Ok(tenferro_einsum_benchmark::cpu_engine(Some(threads))?)
    }
}

pub(super) fn run(params: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let arm = param_str(params, "arm")?;
    let n = param_usize(params, "n")?;
    if n < 1 {
        return Err("latency_exp_chain: n must be >= 1".into());
    }
    let retained_bytes = 4 * std::mem::size_of::<f32>();
    let mut engine = build_engine(threads)?;
    let threads_actual = engine.num_threads();

    let (error, measurement, timer, outside) = match arm {
        "forward_direct_vs_inference" => {
            let input = input_tensor()?;
            let single = engine.exp_read(TensorRead::from_tensor(&input))?;
            let error = check_exp(single.as_slice::<f32>()?)?;
            drop(single);
            let measurement = measure(timing, retained_bytes, || {
                let mut cur = engine.exp_read(TensorRead::from_tensor(&input))?;
                for _ in 1..n {
                    cur = engine.exp_read(TensorRead::from_tensor(&cur))?;
                }
                Ok(cur)
            })?;
            (
                error,
                measurement,
                vec![
                    "N chained concrete TensorAnalytic::exp_read calls",
                    "intrinsic output allocation",
                ],
                vec![
                    "engine/thread-pool construction",
                    "input tensor construction",
                    "single-step correctness check",
                ],
            )
        }
        "forward_eager_untracked" => {
            let runtime = EagerRuntime::new()?;
            let x = runtime.constant_from(input_tensor()?)?;
            if x.tracks_grad() {
                return Err("latency_exp_chain: constant unexpectedly tracks gradients".into());
            }
            let (error, measurement) = runtime.with_eager_session(
                &mut engine,
                |s: &mut EagerSession<'_>| -> Result<(f64, Measurement)> {
                    let single = s.exp(&x)?;
                    let error = check_exp(single.value()?.as_slice::<f32>()?)?;
                    drop(single);
                    let measurement = measure(timing, retained_bytes, || {
                        let mut cur = s.exp(&x)?;
                        for _ in 1..n {
                            cur = s.exp(&cur)?;
                        }
                        Ok(cur)
                    })?;
                    Ok((error, measurement))
                },
            )?;
            (
                error,
                measurement,
                vec![
                    "N chained EagerSession::exp calls",
                    "intrinsic intermediate and output allocation",
                ],
                vec![
                    "engine/thread-pool and eager runtime construction",
                    "leaf construction (input outside tracking/tracked)",
                    "eager session entry",
                    "single-step correctness check",
                ],
            )
        }
        "eager_tracked_forward_backward" => {
            let runtime = EagerRuntime::new()?;
            let (error, measurement) = runtime.with_eager_session(
                &mut engine,
                |s: &mut EagerSession<'_>| -> Result<(f64, Measurement)> {
                    // Correctness on a one-op graph so the derivative is finite.
                    let leaf = s.variable_from(input_tensor()?)?;
                    let y = s.exp(&leaf)?;
                    let loss = s.reduce_sum(&y, None)?;
                    s.backward(&loss)?;
                    let grad = leaf.grad()?.ok_or("latency_exp_chain: missing gradient")?;
                    let error = check_grad(grad.as_slice::<f32>()?)?;
                    leaf.clear_grad()?;
                    drop(grad);
                    drop(loss);
                    drop(y);
                    drop(leaf);

                    let measurement = measure_batches(timing, n * 1024, |iterations| {
                        let leaves = (0..iterations)
                            .map(|_| Ok(s.variable_from(input_tensor()?)?))
                            .collect::<Result<Vec<_>>>()?;
                        let mut outputs = Vec::with_capacity(iterations);
                        let start = Instant::now();
                        for leaf in &leaves {
                            let mut cur = s.exp(leaf)?;
                            for _ in 1..n {
                                cur = s.exp(&cur)?;
                            }
                            let loss = s.reduce_sum(&cur, None)?;
                            s.backward(&loss)?;
                            outputs.push((cur, loss));
                        }
                        let elapsed = start.elapsed().as_nanos();
                        black_box(&outputs);
                        Ok(elapsed)
                    })?;
                    Ok((error, measurement))
                },
            )?;
            (
                error,
                measurement,
                vec![
                    "N tracked EagerSession::exp calls, scalar loss and one backward",
                    "gradient accumulation into the leaf",
                ],
                vec![
                    "engine/thread-pool and eager runtime construction",
                    "fresh tracked leaves (no accumulated gradients)",
                    "eager session entry",
                    "single-step gradient correctness check",
                ],
            )
        }
        other => return Err(format!("latency_exp_chain: unknown arm {other}").into()),
    };

    Ok(CaseOutcome {
        max_rel_error: error,
        measurement: Some(measurement),
        timer,
        outside_timer: outside,
        extra: json!({
            "arm": arm,
            "n": n,
            "dtype": "f32",
            "shape": [2, 2],
            "threads_requested": threads,
            "threads_actual": threads_actual,
            "backend_thread_budget": threads_actual,
            "validation_kind": if arm == "eager_tracked_forward_backward" { "single_step_gradient" } else { "single_step_exp" },
        }),
    })
}

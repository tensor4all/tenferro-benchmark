//! Fixed cpu/latency case (tenferro-benchmark#614, tenferro-rs#2775/#3082).
//!
//! One process measures one arm at one thread count and one chain length N on
//! f32 `[2,2]` `exp`. The four arms are the concrete `exp_read` chain, the
//! eager chain on an untracked constant leaf, the eager chain on a tracked
//! variable leaf with backward, and a backward-only diagnostic. Per-op time is
//! the slope across N = 10 and N = 100 in the runner, never a single N.
//! The legacy tracked-forward-only selector remains for replaying historical commands;
//! the current generated plan selects tracked forward plus backward instead.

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

fn read_cpus_allowed_list() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

pub(super) fn run(params: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let cpus_allowed_list = read_cpus_allowed_list();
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
        "forward_eager_untracked" | "forward_eager_tracked" => {
            let tracked = arm == "forward_eager_tracked";
            let runtime = EagerRuntime::new()?;
            let input = input_tensor()?;
            let x = if tracked {
                runtime.variable_from(input)?
            } else {
                runtime.constant_from(input)?
            };
            if x.tracks_grad() != tracked {
                return Err(format!("latency_exp_chain: tracks_grad mismatch for {arm}").into());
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
        "forward_backward_eager_tracked" => {
            let runtime = EagerRuntime::new()?;
            let (error, measurement) = runtime.with_eager_session(
                &mut engine,
                |s: &mut EagerSession<'_>| -> Result<(f64, Measurement)> {
                    let leaf = s.variable_from(input_tensor()?)?;
                    let mut step = |leaf: &EagerTensor, n: usize| -> Result<_> {
                        let mut cur = s.exp(leaf)?;
                        for _ in 1..n {
                            cur = s.exp(&cur)?;
                        }
                        let loss = s.reduce_sum(&cur, None)?;
                        s.backward(&loss)?;
                        Ok((cur, loss))
                    };
                    drop(step(&leaf, 1)?);
                    let grad = leaf.grad()?.ok_or("latency_exp_chain: missing gradient")?;
                    let error = check_grad(grad.as_slice::<f32>()?)?;
                    let mut batch = |iterations: usize| -> Result<u128> {
                        let leaves = (0..iterations)
                            .map(|_| Ok(runtime.variable_from(input_tensor()?)?))
                            .collect::<Result<Vec<_>>>()?;
                        let mut outputs = Vec::with_capacity(iterations);
                        let start = Instant::now();
                        for leaf in &leaves {
                            outputs.push(step(leaf, n)?);
                        }
                        let elapsed = start.elapsed().as_nanos();
                        black_box((&leaves, &outputs));
                        Ok(elapsed)
                    };
                    if timing.samples != 0 {
                        batch(1)?;
                    }
                    Ok((
                        error,
                        measure_batches(timing, n.saturating_mul(256), batch)?,
                    ))
                },
            )?;
            (
                error,
                measurement,
                vec!["N chained EagerSession::exp calls, scalar reduce_sum, and backward"],
                vec![
                    "engine/thread-pool, eager runtime/session, and fresh tracked leaves",
                    "single-step gradient correctness check",
                ],
            )
        }
        "backward" => {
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

                    // The N-exp forward graph is built once, outside the clock;
                    // the timed operation is the backward pass only.
                    let leaf = s.variable_from(input_tensor()?)?;
                    let mut cur = s.exp(&leaf)?;
                    for _ in 1..n {
                        cur = s.exp(&cur)?;
                    }
                    let loss = s.reduce_sum(&cur, None)?;
                    drop(cur);
                    let measurement = measure(timing, n.max(1) * 256, || {
                        s.backward(&loss)?;
                        Ok(())
                    })?;
                    drop(loss);
                    drop(leaf);
                    Ok((error, measurement))
                },
            )?;
            (
                error,
                measurement,
                vec![
                    "one EagerSession::backward over the prepared N-exp graph",
                    "gradient accumulation into the leaf",
                ],
                vec![
                    "engine/thread-pool and eager runtime construction",
                    "N-exp forward graph construction (untimed)",
                    "scalar loss reduce_sum (untimed)",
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
            "cpus_allowed_list": cpus_allowed_list,
            "validation_kind": if matches!(arm, "backward" | "forward_backward_eager_tracked") { "single_step_gradient" } else { "single_step_exp" },
        }),
    })
}

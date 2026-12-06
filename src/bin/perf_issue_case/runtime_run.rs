//! #2791 and #2834: the per-call cost of a prepared run, and its allocations.
//!
//! #2791: `Runtime::run` re-derived an `InputSignature` from the caller's reads
//! on every call and copied the input list into an owned `Vec`, only to compare
//! the result with the signature the program was prepared for. The timed row is
//! one `Runtime::run` of a prepared one-input program with a complete input
//! list; `run_cached`, which checks nothing per call, is the reference arm, and
//! a counting pass reports the host allocations per run for one and four
//! ordered inputs.
//!
//! #2834: the per-node allocations of the AD fragment loop's per-node program
//! (`run_cached` + `into_tensor`, #2831 measured 17.6 per node) and of the
//! 200-node sin chain + reduce_sum that loop walks. The diagnostic counts the
//! host allocations of one run and divides by the planned node count the run
//! reports.

use super::*;
use tenferro_runtime::CompiledGraph;

/// Build the traced program of a run with `inputs` inputs of `n` f64 elements:
/// `exp(x0) + x1 + ...`, so the program has one read per ordered input.
fn input_list_program(inputs: usize, n: usize) -> Result<CompiledGraph> {
    let trace = TraceContext::new();
    let xs = (0..inputs)
        .map(|_| trace.input_concrete_shape(DType::F64, &[n]))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut y = xs[0].exp()?;
    for x in &xs[1..] {
        y = y.add(x)?;
    }
    let shapes = vec![[n]; inputs];
    let specs: Vec<(&TracedTensor, DType, &[usize])> = xs
        .iter()
        .zip(&shapes)
        .map(|(x, shape)| (x, DType::F64, shape.as_slice()))
        .collect();
    let program = GraphCompiler::new().compile_output_with_specs(&y, &specs)?;
    Ok(program)
}

/// #2791: `Runtime::run` of a prepared program with a complete input list.
pub(super) fn run_input_list(p: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let n = param_usize(p, "n")?;
    let inputs = param_usize(p, "inputs")?;
    let arm = param_str(p, "arm")?;
    if inputs == 0 {
        return Err("inputs must be positive".into());
    }
    let output_bytes = n * std::mem::size_of::<f64>();
    let tensors = (0..inputs)
        .map(|index| Tensor::from_vec_col_major(vec![n], values(n, 2791 + index as u64)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let program = input_list_program(inputs, n)?;
    let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&backend)?)?;
    let runtime = builder.build()?;
    let target = ExecutionEngine::target(&backend);
    let reads: Vec<TensorRead> = tensors.iter().map(TensorRead::from_tensor).collect();
    let prepared = runtime.prepare(&program, &reads, std::slice::from_ref(&target))?;

    // Independent f64 reference for exp(x0) + x1 + ... .
    let mut expected: Vec<f64> = tensors[0]
        .as_slice::<f64>()?
        .iter()
        .map(|value| value.exp())
        .collect();
    for tensor in &tensors[1..] {
        for (expected, value) in expected.iter_mut().zip(tensor.as_slice::<f64>()?) {
            *expected += *value;
        }
    }
    let check = |out: &Tensor| -> Result<f64> {
        let got = out.as_slice::<f64>()?;
        if got.len() != n {
            return Err(format!("expected {n} outputs, got {}", got.len()).into());
        }
        check_tol(
            got.iter()
                .zip(&expected)
                .map(|(got, want)| rel_error(*got, *want))
                .fold(0.0f64, f64::max),
            1e-12,
            "run input list",
        )
    };

    // One ordinary run: correctness, and the engine's lazy state settles here.
    let out = runtime.run(&mut [&mut backend], &prepared, &reads)?;
    let out = out
        .into_iter()
        .next()
        .ok_or("prepared program returned no output")?
        .into_tensor(&mut backend)?;
    let error = check(&out)?;
    drop(out);

    let extra = json!({"n": n, "inputs": inputs, "output_bytes": output_bytes});
    match arm {
        "run" => {
            let measurement = measure(timing, output_bytes, || {
                Ok(runtime.run(&mut [&mut backend], &prepared, &reads)?)
            })?;
            Ok(CaseOutcome {
                max_rel_error: error,
                measurement: Some(measurement),
                timer: vec![
                    "Runtime::run of the prepared program on the caller-held engine",
                    "per-call input list and signature handling",
                    "output_allocation",
                ],
                outside_timer: vec![
                    "backend/runtime construction",
                    "tracing, compilation, preparation",
                    "fixture construction",
                    "correctness_check",
                ],
                extra,
            })
        }
        "run_cached" => {
            let measurement = measure(timing, output_bytes, || {
                Ok(runtime.run_cached(&mut backend, &prepared, &reads)?)
            })?;
            Ok(CaseOutcome {
                max_rel_error: error,
                measurement: Some(measurement),
                timer: vec![
                    "Runtime::run_cached of the same prepared program",
                    "no per-call signature or input-list work",
                    "output_allocation",
                ],
                outside_timer: vec![
                    "backend/runtime construction",
                    "tracing, compilation, preparation",
                    "fixture construction",
                    "correctness_check",
                ],
                extra,
            })
        }
        "counter" => {
            let repeats = 8usize;
            // A settled `run_cached` first, so its lazy state is not counted.
            black_box(runtime.run_cached(&mut backend, &prepared, &reads)?);
            let (_, run_allocations, run_bytes) = count_allocations(|| {
                for _ in 0..repeats {
                    let outputs = runtime.run(&mut [&mut backend], &prepared, &reads)?;
                    black_box(&outputs);
                }
                Ok(())
            })?;
            let (_, cached_allocations, cached_bytes) = count_allocations(|| {
                for _ in 0..repeats {
                    let outputs = runtime.run_cached(&mut backend, &prepared, &reads)?;
                    black_box(&outputs);
                }
                Ok(())
            })?;
            let counters: Vec<Value> = [
                ("Runtime::run", run_allocations, run_bytes),
                (
                    "Runtime::run_cached (no per-call check)",
                    cached_allocations,
                    cached_bytes,
                ),
            ]
            .into_iter()
            .map(|(op, allocations, bytes)| {
                json!({
                    "op": op,
                    "output_bytes": output_bytes,
                    "host_allocations_per_op": allocations as f64 / repeats as f64,
                    "host_allocated_bytes_per_op": bytes as f64 / repeats as f64,
                    "allocated_bytes_over_output_bytes": bytes as f64 / repeats as f64
                        / output_bytes as f64,
                })
            })
            .collect();
            let mut extra = extra;
            extra["counters"] = json!(counters);
            extra["counter_source"] =
                json!("counting global allocator in this process, per complete Runtime::run");
            extra["unavailable"] = json!([
                "per-allocation sizes and kinds",
                "pooled buffer reuse (invisible to the host allocator)"
            ]);
            Ok(CaseOutcome {
                max_rel_error: error,
                measurement: None,
                timer: vec![],
                outside_timer: vec!["everything (counter diagnostic, no timing)"],
                extra,
            })
        }
        other => Err(format!("unknown runtime_run_input_list arm {other}").into()),
    }
}

/// #2834: host allocations and dispatch cost of one node of the AD fragment
/// loop, and of a `nodes`-long sin chain, both through `Runtime::run_cached`.
pub(super) fn node_allocations(p: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let n = param_usize(p, "n")?;
    let nodes = param_usize(p, "nodes")?;
    let arm = param_str(p, "arm")?;
    let reduce = arm.starts_with("chain");
    let counted = arm.ends_with("_counter");
    let chain_nodes = if reduce { nodes } else { 1 };
    if chain_nodes == 0 {
        return Err("nodes must be positive".into());
    }
    let x_data = values(n, 2834);
    let x = Tensor::from_vec_col_major(vec![n], x_data.clone())?;
    // Program: `sin` applied `chain_nodes` times to one f64 input. The chain arm
    // reduces the whole tensor to a scalar, as #2831's 200-node sin chain +
    // reduce_sum does. One `run_cached` of the single-node program is one node of
    // the AD fragment loop the issue counts allocations for.
    let trace = TraceContext::new();
    let input = trace.input_concrete_shape(DType::F64, &[n])?;
    let mut y = input.sin()?;
    for _ in 1..chain_nodes {
        y = y.sin()?;
    }
    let out = if reduce { y.reduce_sum(Some(&[0]))? } else { y };
    let program =
        GraphCompiler::new().compile_output_with_specs(&out, &[(&input, DType::F64, &[n])])?;
    let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&backend)?)?;
    let runtime = builder.build()?;
    let target = ExecutionEngine::target(&backend);
    let reads = [TensorRead::from_tensor(&x)];
    let prepared = runtime.prepare(&program, &reads, std::slice::from_ref(&target))?;

    // Independent f64 reference: sin applied `chain_nodes` times, summed when the
    // chain arm reduces.
    let mut expected = x_data;
    for _ in 0..chain_nodes {
        for value in expected.iter_mut() {
            *value = value.sin();
        }
    }
    let expected = if reduce {
        vec![expected.iter().sum::<f64>()]
    } else {
        expected
    };
    let output_bytes = expected.len() * std::mem::size_of::<f64>();
    let check = |out: &Tensor| -> Result<f64> {
        let got = out.as_slice::<f64>()?;
        if got.len() != expected.len() {
            return Err(format!("expected {} outputs, got {}", expected.len(), got.len()).into());
        }
        check_tol(
            got.iter()
                .zip(&expected)
                .map(|(got, want)| rel_error(*got, *want))
                .fold(0.0f64, f64::max),
            1e-12,
            "sin node chain",
        )
    };
    // One run: correctness, and the engine's lazy state settles here.
    let out = runtime.run_cached(&mut backend, &prepared, &reads)?;
    let out = out
        .into_iter()
        .next()
        .ok_or("prepared program returned no output")?
        .into_tensor(&mut backend)?;
    let error = check(&out)?;
    drop(out);

    let planned_nodes = program.program().operations().len();
    let commands = prepared.execution_command_count();
    let (regions, instructions) = prepared.elementwise_region_summary();
    let mut extra = json!({
        "n": n,
        "nodes": chain_nodes,
        "planned_nodes": planned_nodes,
        "commands": commands,
        "elementwise_regions": regions,
        "elementwise_instructions": instructions,
        "output_bytes": output_bytes,
    });
    if !counted {
        let measurement = measure(timing, output_bytes, || {
            Ok(runtime.run_cached(&mut backend, &prepared, &reads)?)
        })?;
        let timer = if reduce {
            vec![
                "Runtime::run_cached of the prepared sin chain + reduce_sum",
                "per-node dispatch",
                "output_allocation",
            ]
        } else {
            vec![
                "Runtime::run_cached of one prepared sin node",
                "per-call dispatch, the AD fragment loop's per-node entry",
                "output_allocation",
            ]
        };
        return Ok(CaseOutcome {
            max_rel_error: error,
            measurement: Some(measurement),
            timer,
            outside_timer: vec![
                "backend/runtime construction",
                "tracing, compilation, preparation",
                "fixture construction",
                "correctness_check",
            ],
            extra,
        });
    }
    let repeats = 8usize;
    black_box(runtime.run_cached(&mut backend, &prepared, &reads)?);
    let (_, allocations, bytes) = count_allocations(|| {
        for _ in 0..repeats {
            let outputs = runtime.run_cached(&mut backend, &prepared, &reads)?;
            let outputs: Vec<Tensor> = outputs
                .into_iter()
                .map(|output| output.into_tensor(&mut backend))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            black_box(&outputs);
        }
        Ok(())
    })?;
    let per_run = allocations as f64 / repeats as f64;
    let bytes_per_run = bytes as f64 / repeats as f64;
    extra["host_allocations_per_run"] = json!(per_run);
    extra["host_allocated_bytes_per_run"] = json!(bytes_per_run);
    extra["host_allocations_per_planned_node"] = json!(per_run / planned_nodes.max(1) as f64);
    extra["host_allocated_bytes_per_planned_node"] =
        json!(bytes_per_run / planned_nodes.max(1) as f64);
    extra["host_allocations_per_command"] = json!(per_run / commands.max(1) as f64);
    extra["counters"] = json!([{
        "op": if reduce { "Runtime::run_cached + into_tensor (sin chain + reduce_sum)" }
                 else { "Runtime::run_cached + into_tensor (one sin node)" },
        "output_bytes": output_bytes,
        "host_allocations_per_op": per_run,
        "host_allocated_bytes_per_op": bytes_per_run,
        "allocated_bytes_over_output_bytes": bytes_per_run / output_bytes as f64,
    }]);
    extra["counter_source"] =
        json!("counting global allocator in this process, per run_cached plus into_tensor");
    extra["unavailable"] = json!([
        "per-allocation sizes and kinds",
        "pooled buffer reuse (invisible to the host allocator)"
    ]);
    Ok(CaseOutcome {
        max_rel_error: error,
        measurement: None,
        timer: vec![],
        outside_timer: vec!["everything (counter diagnostic, no timing)"],
        extra,
    })
}

//! GPU linalg JVP/VJP benchmark runner for tenferro-cuda-trace.
//!
//! ```text
//! benchmark_gpu_linalg_ad OUTPUT_JSONL DEVICE_ORDINAL PROBLEM_FILTER -- SUITE.yaml...
//! ```

use std::hint::black_box;
use std::panic;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tenferro_einsum_benchmark::tenferro_compat::GraphCompilerCompat;

use serde_json::{json, Value};
use tenferro_ad::{AdContext, EagerRuntime, EagerSession, EagerTensor};
use tenferro_einsum_benchmark::spd_from_base;
use tenferro_einsum_benchmark::verification_mode;
use tenferro_gpu::cuda::{
    cuda_runtime_engine_registration, download_tensor, gpu_available, upload_tensor, CudaEngine,
    CudaRuntime,
};
use tenferro_linalg::{EagerLinalgOps, Eigh, Lu, Qr, Svd, TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor};
use tenferro_tensor::{DeviceKind, GpuBackendKind, Tensor};

/// Backend identity of the deferred-batch throughput mode.
///
/// The per-call latency route reports `tenferro-cuda-trace`; a throughput row and
/// a latency row must never be joined into one ratio or summary, so the throughput
/// mode carries its own backend name.
const DEFERRED_BATCH_BACKEND: &str = "tenferro-cuda-trace-deferred-batch";
const LATENCY_BACKEND: &str = "tenferro-cuda-trace";
/// The eager AD arm, selected per process by `GPU_BENCH_AD_ARM`.
///
/// It is a separate backend identity, not a variant of the trace row: the two
/// paths enter different APIs, and the eager row states that its own AD
/// preparation runs inside the sample.
const EAGER_BACKEND: &str = "tenferro-cuda-eager";

/// Which Rust AD path this process measures.
///
/// The collector starts one process per Rust arm, so the selection is
/// process-wide. Unset means the trace path, which keeps every existing
/// invocation unchanged.
fn ad_arm() -> String {
    std::env::var("GPU_BENCH_AD_ARM").unwrap_or_else(|_| LATENCY_BACKEND.to_string())
}

/// Deferred runs enqueued per timed throughput sample (one retirement per batch).
fn deferred_batch_k() -> usize {
    std::env::var("GPU_BENCH_DEFERRED_BATCH_K")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|k| *k > 0)
        .unwrap_or(64)
}

/// Whether this case is timed with one retirement per K calls.
///
/// The timing route belongs to the suite's collection mode (`defaults.measure`
/// or a per-case `measure`), not to the workload class: `gpu/linalg_ad_throughput`
/// keeps its deferred-batch route for a case whose `regime` is `latency` (a
/// per-call overhead probe still measured with one retirement per batch).
/// Suites that declare no `measure` keep the original mapping from `regime`.
fn deferred_route(problem: &serde_yaml::Value, suite_measure: &str) -> bool {
    let measure = problem["measure"].as_str().unwrap_or(suite_measure);
    match measure {
        "deferred_batch" => true,
        "per_call" => false,
        _ => problem["regime"].as_str() == Some("throughput"),
    }
}

/// Enqueue `count` prepared runs on the caller-held engine and retire the whole
/// batch once.
///
/// tenferro-rs #2206 removed `PreparedDeferred`/`run_prepared_deferred`: a GPU
/// `Runtime::run` returns once its work is queued, so `K` runs back to back are
/// `K` enqueues and one caller-side `synchronize` is the single retirement.
fn run_deferred_batch(
    runtime: &Runtime,
    engine: &mut CudaEngine,
    runtime_sync: &CudaRuntime,
    prepared: &tenferro_runtime::Prepared,
    count: usize,
) -> Result<(f64, Vec<Vec<Tensor>>), String> {
    let start = Instant::now();
    let mut runs = Vec::with_capacity(count);
    for _ in 0..count {
        let outputs = runtime
            .run(&mut [&mut *engine], prepared, &[])
            .map_err(|e| format!("deferred enqueue: {e}"))?;
        runs.push(
            outputs
                .into_iter()
                .map(|output| output.into_tensor(&mut *engine))
                .collect::<tenferro_tensor::Result<Vec<_>>>()
                .map_err(|e| format!("deferred materialization: {e}"))?,
        );
    }
    sync_runtime(runtime_sync)?;
    Ok((start.elapsed().as_secs_f64() * 1000.0, runs))
}

fn clock_ramp_ms() -> u64 {
    std::env::var("GPU_BENCH_CLOCK_RAMP_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(300)
}

/// Keep the GPU busy before each timed AD case so short cases do not sample a
/// ramping clock; CPU verification between cases lets the clocks drop again.
fn ramp_gpu_clocks(mut step: impl FnMut() -> Result<(), String>) -> Result<(), String> {
    let millis = clock_ramp_ms();
    if millis == 0 {
        return Ok(());
    }
    let deadline = Instant::now() + Duration::from_millis(millis);
    while Instant::now() < deadline {
        step()?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = &args[1];
    let device_ordinal: usize = args[2].parse().expect("DEVICE_ORDINAL must be usize");
    // A probe may name one case or a comma-separated list of them.
    let problem_filter: Vec<&str> = args[3].split(',').filter(|name| !name.is_empty()).collect();
    let sep = args.iter().position(|a| a == "--").expect("missing --");
    let suite_paths: Vec<&str> = args[sep + 1..].iter().map(String::as_str).collect();

    let cuda_available = gpu_available();

    let timestamp = utc_timestamp();
    let benchmark_commit = git_commit(".");
    let tenferro_commit = git_commit("extern/tenferro-rs");
    let mut lines: Vec<String> = Vec::new();

    for suite_path in suite_paths {
        let suite_text = std::fs::read_to_string(suite_path)
            .unwrap_or_else(|e| panic!("cannot read {suite_path}: {e}"));
        let suite: serde_yaml::Value =
            serde_yaml::from_str(&suite_text).expect("invalid suite YAML");
        let suite_id = suite["suite_id"].as_str().unwrap_or("unknown").to_string();
        let suite_measure = suite["defaults"]["measure"].as_str().unwrap_or("");

        for problem in suite["problems"].as_sequence().expect("problems list") {
            let pid = problem["id"].as_str().unwrap_or("");
            if !problem_filter.is_empty() && !problem_filter.contains(&pid) {
                continue;
            }
            // Resolve and enforce the verification contract before anything runs:
            // a manifest may not declare a check this runner cannot honour, and
            // may not drop the check without saying why.
            let problem = verification_mode::resolve(problem, &suite["defaults"])
                .unwrap_or_else(|error| panic!("{suite_path}: {error}"));
            let problem = &problem;
            let rec = if !cuda_available {
                stub(
                    &suite_id,
                    problem,
                    LATENCY_BACKEND,
                    device_ordinal,
                    "not_configured",
                    "no CUDA GPU available",
                    &timestamp,
                    benchmark_commit.as_deref(),
                    tenferro_commit.as_deref(),
                )
            } else {
                dispatch(
                    &suite_id,
                    problem,
                    suite_measure,
                    device_ordinal,
                    &timestamp,
                    benchmark_commit.as_deref(),
                    tenferro_commit.as_deref(),
                )
            };
            lines.push(serde_json::to_string(&rec).unwrap());
        }
    }

    std::fs::write(
        out_path,
        lines.join("\n") + if lines.is_empty() { "" } else { "\n" },
    )
    .expect("failed to write output");
}

fn dispatch(
    suite_id: &str,
    problem: &serde_yaml::Value,
    suite_measure: &str,
    device_ordinal: usize,
    ts: &str,
    bc: Option<&str>,
    tc: Option<&str>,
) -> Value {
    let phase = problem["op"].as_str().unwrap_or("");
    let throughput = deferred_route(problem, suite_measure);
    let arm = ad_arm();
    let eager_arm = arm == EAGER_BACKEND;
    let verify_mode =
        verification_mode::resolved_mode(problem).expect("verify.mode resolved at load");
    let measure_only_reason =
        verification_mode::resolved_measure_only_reason(problem).map(str::to_string);
    let measure_only = verify_mode.is_measure_only();
    let backend = if eager_arm {
        EAGER_BACKEND
    } else if throughput {
        DEFERRED_BATCH_BACKEND
    } else {
        LATENCY_BACKEND
    };
    if arm != LATENCY_BACKEND && arm != EAGER_BACKEND {
        return stub(
            suite_id,
            problem,
            &arm,
            device_ordinal,
            "unsupported",
            &format!("unknown Rust AD arm: {arm}"),
            ts,
            bc,
            tc,
        );
    }
    let eager_deferred = eager_arm && throughput;
    if eager_deferred {
        // The eager API has no deferred-batch route: each measured call is one
        // forward plus one derivative on the caller-held engine, which is the
        // per-call contract. Declaring it here keeps a throughput row from
        // silently publishing a per-call number under the throughput name.
        return stub(
            suite_id,
            problem,
            backend,
            device_ordinal,
            "unsupported",
            "the eager AD arm has no deferred-batch throughput route",
            ts,
            bc,
            tc,
        );
    }
    if phase != "jvp" && phase != "vjp" {
        return stub(
            suite_id,
            problem,
            backend,
            device_ordinal,
            "not_configured",
            &format!("unsupported op: {phase}"),
            ts,
            bc,
            tc,
        );
    }

    let n_warmup = std::env::var("BENCH_WARMUPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| yaml_usize(&problem["run"]["warmups"], 3));
    let n_runs = std::env::var("BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| yaml_usize(&problem["run"]["runs"], 7));
    let verify_only = std::env::var("GPU_BENCH_VERIFY_ONLY").as_deref() == Ok("1");
    let diagnostic = suite_id == "gpu/linalg_ad_latency";
    if throughput && diagnostic {
        return stub(
            suite_id,
            problem,
            backend,
            device_ordinal,
            "unsupported",
            "the single-call latency diagnostic has no deferred-batch throughput route",
            ts,
            bc,
            tc,
        );
    }

    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| -> Result<_, String> {
        // A clone shares the backend's runtime and allocation domain.
        // Independently constructed backends target the same CUDA device but own
        // distinct allocation domains, so tensors uploaded through the transfer
        // backend are rejected by the compute engine and by the traced runtime.
        // tenferro-gpu v0.8.0 fixes an engine's runtime engine id
        // (`tenferro.cuda.default.v1`); the extensions below use the reported id.
        let mut compute_bk = CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(
            u32::try_from(device_ordinal).expect("device ordinal fits u32"),
        ))
        .map_err(|e| format!("compute engine: {e}"))?;
        // Transfers use the compute engine's own runtime (tenferro-rs #2206:
        // one engine owns one logical stream and allocation domain).
        let transfer_rt = compute_bk.runtime().clone();
        let ad = problem["linalg_ad"]
            .as_mapping()
            .ok_or("missing linalg_ad block")?;
        let loss = yaml_str(ad.get("loss").unwrap_or(&serde_yaml::Value::Null), "");
        let n = yaml_usize(ad.get("n").unwrap_or(&serde_yaml::Value::Null), 0);
        let matrix_seed = yaml_u64(ad.get("matrix_seed").unwrap_or(&serde_yaml::Value::Null), 0);
        let rhs_seed = yaml_u64(ad.get("rhs_seed").unwrap_or(&serde_yaml::Value::Null), 0);
        let rhs_cols = yaml_usize(ad.get("rhs_cols").unwrap_or(&serde_yaml::Value::Null), 1);

        let loss_spec = parse_loss(loss, matrix_seed, rhs_seed, rhs_cols)?;

        let mut times_ms = Vec::new();
        let mut batch_ms = Vec::new();
        let mut count = 1usize;
        let initial;
        let final_values;

        if eager_arm {
            let sampled = run_eager_case(
                phase,
                n,
                &loss_spec,
                &mut compute_bk,
                &transfer_rt,
                device_ordinal,
                n_warmup,
                n_runs,
                verify_only,
                measure_only,
            )?;
            times_ms = sampled.times_ms;
            batch_ms = sampled.batch_ms;
            initial = sampled.initial;
            final_values = sampled.final_values;
        } else {
            let outputs = build_ad_outputs(phase, n, &loss_spec, &transfer_rt)?;
            sync_runtime(&transfer_rt)?;

            let output_refs: Vec<&TracedTensor> = outputs.iter().collect();
            let mut compiler = GraphCompiler::new();
            let program = compiler
                .compile_outputs(&output_refs)
                .map_err(|e| format!("compile: {e}"))?;

            let runtime = cuda_runtime_with_extensions(&compute_bk)?;
            let target = ExecutionEngine::target(&compute_bk);
            let prepared = runtime
                .prepare(&program, &[], std::slice::from_ref(&target))
                .map_err(|e| format!("prepare: {e}"))?;

            if !throughput {
                // Setup and the initial execution are untimed, including with zero
                // warmups. Every measured call uses the same prepared program and
                // caller-held engine and waits for device completion.
                let probe = runtime
                    .run(&mut [&mut compute_bk], &prepared, &[])
                    .map_err(|e| format!("initial run: {e}"))?
                    .into_iter()
                    .map(|output| output.into_tensor(&mut compute_bk))
                    .collect::<tenferro_tensor::Result<Vec<_>>>()
                    .map_err(|e| format!("initial materialization: {e}"))?;
                sync_runtime(&transfer_rt)?;
                // A measure_only case runs no check, so it neither downloads nor
                // serialises its outputs: the whole point of the mode is that the
                // verification share of the case is zero, and the record says so.
                initial = if measure_only {
                    Vec::new()
                } else {
                    export_outputs(&transfer_rt, &probe, device_ordinal)?
                };
                let bytes = probe
                    .iter()
                    .map(|v| v.shape().iter().product::<usize>() * 8)
                    .sum::<usize>();
                drop(probe);
                if !verify_only {
                    let mut batch = |count: usize| -> Result<f64, String> {
                        let mut retained = Vec::with_capacity(count);
                        sync_runtime(&transfer_rt)?;
                        let start = Instant::now();
                        for _ in 0..count {
                            retained.push(
                                runtime
                                    .run(&mut [&mut compute_bk], &prepared, &[])
                                    .map_err(|e| format!("run: {e}"))?,
                            );
                            sync_runtime(&transfer_rt)?;
                        }
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        black_box(&retained);
                        Ok(elapsed)
                    };
                    ramp_gpu_clocks(|| {
                        let _ = batch(1)?;
                        Ok(())
                    })?;
                    for _ in 0..n_warmup {
                        batch(1)?;
                    }
                    let cap = ((256usize << 20) / bytes.max(1)).clamp(1, 4096);
                    while batch(count)? < 2.0 && count < cap {
                        count = (count * 2).min(cap);
                    }
                    for _ in 0..n_runs {
                        let duration = batch(count)?;
                        batch_ms.push(duration);
                        times_ms.push(duration / count as f64);
                    }
                }
                let final_outputs = runtime
                    .run(&mut [&mut compute_bk], &prepared, &[])
                    .map_err(|e| format!("final run: {e}"))?
                    .into_iter()
                    .map(|output| output.into_tensor(&mut compute_bk))
                    .collect::<tenferro_tensor::Result<Vec<_>>>()
                    .map_err(|e| format!("final materialization: {e}"))?;
                sync_runtime(&transfer_rt)?;
                final_values = if measure_only {
                    Vec::new()
                } else {
                    export_outputs(&transfer_rt, &final_outputs, device_ordinal)?
                };
            } else {
                // Throughput mode: K prepared runs enqueued per timed sample on one
                // caller-held engine, then one retirement. Per-call time is
                // sample_ms / K, which is a throughput measurement and is never
                // joined with the per-call latency rows.
                let configured_k = deferred_batch_k();
                let mut effective_k = configured_k;
                let sampled = (|| -> Result<(Vec<Tensor>, Option<Vec<Tensor>>), String> {
                    // Probe batch outside the clocks: proves the route, bounds
                    // retention from one output set and supplies the initial
                    // verification outputs. One run is enough for the bound, so
                    // a large configured K cannot overshoot the retention budget
                    // before it is clamped.
                    let (_, mut probe) =
                        run_deferred_batch(&runtime, &mut compute_bk, &transfer_rt, &prepared, 1)?;
                    let bytes: usize = probe
                        .first()
                        .map(|run| {
                            run.iter()
                                .map(|v| v.shape().iter().product::<usize>() * 8)
                                .sum::<usize>()
                        })
                        .unwrap_or(1);
                    effective_k =
                        configured_k.min(((256usize << 20) / bytes.max(1)).clamp(1, 4096));
                    // First probe run proves one run's outputs, the last one
                    // supplies the final verification outputs.
                    let initial_out = if probe.len() > 1 {
                        probe.remove(0)
                    } else {
                        probe
                            .pop()
                            .ok_or_else(|| "deferred batch returned no run".to_string())?
                    };
                    let mut last_timed: Option<Vec<Tensor>> = probe.pop();
                    if verify_only {
                        // Verification-only lane: no clocks, same route.
                        let (_, runs) = run_deferred_batch(
                            &runtime,
                            &mut compute_bk,
                            &transfer_rt,
                            &prepared,
                            1,
                        )?;
                        last_timed = runs.into_iter().last();
                    } else {
                        for _ in 0..n_warmup {
                            let (_, runs) = run_deferred_batch(
                                &runtime,
                                &mut compute_bk,
                                &transfer_rt,
                                &prepared,
                                effective_k,
                            )?;
                            last_timed = runs.into_iter().last();
                            black_box(last_timed.as_ref().map(Vec::len));
                        }
                        for _ in 0..n_runs {
                            let (duration, runs) = run_deferred_batch(
                                &runtime,
                                &mut compute_bk,
                                &transfer_rt,
                                &prepared,
                                effective_k,
                            )?;
                            batch_ms.push(duration);
                            times_ms.push(duration / effective_k as f64);
                            last_timed = runs.into_iter().last();
                            black_box(last_timed.as_ref().map(Vec::len));
                        }
                    }
                    Ok((initial_out, last_timed))
                })();
                count = effective_k;
                let (initial_out, final_out) = sampled?;
                initial = if measure_only {
                    Vec::new()
                } else {
                    export_outputs(&transfer_rt, &initial_out, device_ordinal)?
                };
                let final_outputs =
                    final_out.ok_or("no deferred-batch result available for verification")?;
                final_values = if measure_only {
                    Vec::new()
                } else {
                    export_outputs(&transfer_rt, &final_outputs, device_ordinal)?
                };
            }
        } // end of the trace path; the eager path filled the same locals above

        Ok((
            times_ms,
            json!({"initial": initial, "final": final_values}),
            {
                let mut sampling = json!({"operations_per_sample":count,"batch_ms":batch_ms,"retention_budget_bytes":256usize<<20,
                "target_batch_ms":2,"warmups":n_warmup,"scope": "steady_state_host_api_plus_device_sync",
                "synchronization_policy": "after_each_operation",
                "setup": "fixtures/transfers, graph construction, compilation, preparation, engine/runtime initialization and initial execution outside clocks"});
                if throughput {
                    // The explicit mode note keeps a throughput row from ever
                    // being read (or averaged) as a per-call latency row.
                    sampling["synchronization_policy"] = json!("after_batch");
                    sampling["mode"] = json!("throughput");
                    sampling["execution_mode"] = json!("deferred-batch");
                    sampling["deferred_batch"] = json!({
                        "configured_k":deferred_batch_k(),
                        "effective_k":count,
                        "enqueues_per_sample":count,
                        "retirements_per_sample":1,
                        "per_call_time":"sample_ms / effective_k"
                    });
                    sampling["scope"] =
                        json!("steady_state_batched_host_api_plus_one_retirement_per_k_samples");
                }
                if eager_arm {
                    // The eager row times the same logical work as the trace
                    // row (forward plus derivative), but its own AD preparation
                    // is part of the sample: the eager API exposes no separate
                    // prepare step, and the record says so instead of claiming
                    // the trace policy.
                    sampling["execution_mode"] = json!("eager");
                    sampling["eager"] = json!({
                        "forward_and_derivative_inside_timing": true,
                        "ad_prepare_inside_timing": true,
                        "policy": "forward_and_derivative_inside_timing_with_eager_ad_prepare"
                    });
                    sampling["setup"] = json!(
                        "fixtures/transfers, eager leaves, engine/runtime initialization and initial execution outside clocks"
                    );
                }
                sampling
            },
        ))
    }));

    match result {
        Ok(Ok((times_ms, verification_outputs, sampling))) => {
            let mut rec = if verify_only {
                stub(
                    suite_id,
                    problem,
                    backend,
                    device_ordinal,
                    "verification_only",
                    "awaiting independent numerical verification",
                    ts,
                    bc,
                    tc,
                )
            } else {
                ok_record(
                    suite_id,
                    problem,
                    backend,
                    device_ordinal,
                    n_warmup,
                    n_runs,
                    timing_stats(&times_ms),
                    ts,
                    bc,
                    tc,
                )
            };
            rec["execution"]["execution_path"] = json!(if eager_arm {
                "eager-runtime-forward-and-derivative-caller-held-engine-linalg-ad"
            } else if throughput {
                "trace-runtime-run-caller-held-engine-linalg-ad-deferred-batch"
            } else {
                "trace-runtime-run-caller-held-engine-linalg-ad"
            });
            rec["execution"]["synchronization"] = json!(
                "native CUDA synchronization; initial/final verification downloads outside timing"
            );
            rec["verification"]["mode"] = json!(verify_mode.as_str());
            if measure_only {
                // The row is a measurement and stays `ok`; only its
                // verification says that no check was run, and why.
                rec["verification"]["status"] = json!("not_run");
                rec["verification"]["reference_backend"] = Value::Null;
                rec["verification"]["reason"] = json!(measure_only_reason
                    .clone()
                    .expect("measure_only reason resolved at load"));
            } else {
                rec["verification"]["status"] = json!("skipped");
                rec["verification"]["reason"] = json!("awaiting independent CPU AD verification");
            }
            rec["execution"]["notes"] = json!(json!({"verification_outputs":if measure_only {Value::Null} else {verification_outputs},
                "sampling":if verify_only {Value::Null} else {sampling},
                "session_policy": if eager_arm {
                    "one caller-held CUDA engine; each sample runs the eager forward and the eager jvp/vjp on it, and includes the eager API's own AD preparation"
                } else if throughput {
                    "K Runtime::run calls are enqueued on one caller-held CUDA engine and paid one caller-side retirement barrier per K-run batch"
                } else {
                    "Runtime::run executes on one caller-held CUDA engine; an explicit device synchronize after each call is the per-call barrier"
                },
                "device_uuid":std::env::var("CUDA_VISIBLE_DEVICES").ok(),
                "physical_device_index":std::env::var("GPU_BENCH_PHYSICAL_DEVICE").ok()})
            .to_string());
            rec
        }
        Ok(Err(msg)) => {
            let (status, reason) = classify_linalg_ad_error(&msg);
            stub(
                suite_id,
                problem,
                backend,
                device_ordinal,
                status,
                &reason,
                ts,
                bc,
                tc,
            )
        }
        Err(_) => stub(
            suite_id,
            problem,
            backend,
            device_ordinal,
            "runtime_failed",
            "panic during linalg AD benchmark",
            ts,
            bc,
            tc,
        ),
    }
}

/// Timing and verification outputs of one eager AD case.
struct EagerCase {
    times_ms: Vec<f64>,
    batch_ms: Vec<f64>,
    initial: Vec<Value>,
    final_values: Vec<Value>,
}

/// Measure one eager AD case: forward plus derivative, per call.
///
/// The boundary matches the CPU eager rows: the forward pass and the eager
/// API's own AD preparation are inside the sample, because the eager surface
/// has no separate prepare step. Leaves, seeds and the runtime are built before
/// the clock; materialization and downloads happen after it.
#[allow(clippy::too_many_arguments)]
fn run_eager_case(
    phase: &str,
    n: usize,
    loss: &LossKind,
    engine: &mut CudaEngine,
    rt: &CudaRuntime,
    device_ordinal: usize,
    n_warmup: usize,
    n_runs: usize,
    verify_only: bool,
    measure_only: bool,
) -> Result<EagerCase, String> {
    // The eager runtime needs the same semantic extension rules the trace path
    // registers: without them, `jvp`/`vjp` on a linalg op fails with "family
    // tenferro-linalg.linalg.v1 has no Linearize AD rule".
    let ctx =
        EagerRuntime::with_ad_context(ad_context()).map_err(|e| format!("eager runtime: {e}"))?;

    // A device runtime does not accept an unpinned host tensor as an eager
    // leaf's storage, so the fixture is uploaded first and the leaves are built
    // from device tensors inside a session, before any clock starts.
    let matrix = match *loss {
        LossKind::SvdS { matrix_seed }
        | LossKind::Qr { matrix_seed }
        | LossKind::Lu { matrix_seed } => well_conditioned_matrix(n, matrix_seed),
        LossKind::Eigh { matrix_seed } | LossKind::Solve { matrix_seed, .. } => {
            spd_matrix(n, matrix_seed)
        }
    };
    let matrix = upload_tensor(rt, &tensor_f64(&[n, n], matrix))
        .map_err(|e| format!("eager fixture upload: {e}"))?;
    let rhs = match *loss {
        LossKind::Solve {
            rhs_seed, rhs_cols, ..
        } => Some(
            upload_tensor(
                rt,
                &tensor_f64(&[n, rhs_cols], data_for_shape(&[n, rhs_cols], rhs_seed)),
            )
            .map_err(|e| format!("eager rhs upload: {e}"))?,
        ),
        _ => None,
    };
    let (wrt, rhs) = ctx
        .with_eager_session(
            engine,
            |session| -> tenferro_ad::error::Result<(EagerTensor, Option<EagerTensor>)> {
                let wrt = session.variable_from(matrix)?;
                let rhs = match rhs {
                    Some(rhs) => Some(session.constant_from(rhs)?),
                    None => None,
                };
                Ok((wrt, rhs))
            },
        )
        .map_err(|e| format!("eager fixture: {e}"))?;

    let tangent = if phase == "jvp" {
        let seed = tangent_seed(loss.matrix_seed());
        let tangent = upload_tensor(rt, &tensor_f64(&[n, n], data_for_shape(&[n, n], seed)))
            .map_err(|e| format!("eager tangent upload: {e}"))?;
        Some(
            ctx.with_eager_session(
                engine,
                |session| -> tenferro_ad::error::Result<EagerTensor> {
                    session.constant_from(tangent)
                },
            )
            .map_err(|e| format!("eager tangent: {e}"))?,
        )
    } else {
        None
    };
    let cotangent = if phase == "vjp" {
        let cotangent = upload_tensor(rt, &tensor_f64(&[], vec![1.0]))
            .map_err(|e| format!("eager cotangent upload: {e}"))?;
        Some(
            ctx.with_eager_session(
                engine,
                |session| -> tenferro_ad::error::Result<EagerTensor> {
                    session.constant_from(cotangent)
                },
            )
            .map_err(|e| format!("eager cotangent: {e}"))?,
        )
    } else {
        None
    };
    sync_runtime(rt)?;

    // One sample: `count` forward+derivative pairs, then one retirement. The
    // outputs stay alive until the clock stops, like the trace route's batch.
    let mut sample = |count: usize| -> Result<(f64, Vec<Tensor>), String> {
        let mut retained: Vec<(EagerTensor, EagerTensor)> = Vec::with_capacity(count);
        sync_runtime(rt)?;
        let start = Instant::now();
        for _ in 0..count {
            let output = ctx
                .with_eager_session(
                    &mut *engine,
                    |session| -> tenferro_ad::error::Result<EagerTensor> {
                        eager_forward(session, loss, &wrt, rhs.as_ref())
                    },
                )
                .map_err(|e| format!("eager forward: {e}"))?;
            let derivative = ctx
                .with_eager_session(&mut *engine, |session| match phase {
                    "jvp" => session.jvp(
                        &output,
                        &wrt,
                        tangent.as_ref().expect("jvp tangent prepared"),
                    ),
                    "vjp" => session.vjp(
                        &output,
                        &wrt,
                        cotangent.as_ref().expect("vjp cotangent prepared"),
                    ),
                    other => Err(tenferro_ad::Error::runtime_state(
                        "gpu_linalg_ad",
                        tenferro_runtime::ErrorPhase::Execution,
                        format!("unsupported phase: {other}"),
                    )),
                })
                .map_err(|e| format!("eager {phase}: {e}"))?;
            retained.push((output, derivative));
        }
        sync_runtime(rt)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        black_box(retained.len());
        let (output, derivative) = retained
            .pop()
            .ok_or_else(|| "eager sample produced no result".to_string())?;
        // Conversion is not part of the measured region.
        let tensors = vec![
            ctx.with_eager_session(&mut *engine, |session| session.duplicate_value(&output))
                .map_err(|e| format!("eager output materialization: {e}"))?,
            ctx.with_eager_session(&mut *engine, |session| session.duplicate_value(&derivative))
                .map_err(|e| format!("eager derivative materialization: {e}"))?,
        ];
        Ok((elapsed, tensors))
    };

    let (_, initial_tensors) = sample(1)?;
    let initial = if measure_only {
        Vec::new()
    } else {
        export_outputs(rt, &initial_tensors, device_ordinal)?
    };
    let bytes = initial_tensors
        .iter()
        .map(|value| value.shape().iter().product::<usize>() * 8)
        .sum::<usize>()
        .max(1);
    drop(initial_tensors);

    let mut times_ms = Vec::new();
    let mut batch_ms = Vec::new();
    if !verify_only {
        ramp_gpu_clocks(|| {
            let _ = sample(1)?;
            Ok(())
        })?;
        for _ in 0..n_warmup {
            sample(1)?;
        }
        let cap = ((256usize << 20) / bytes).clamp(1, 4096);
        let mut count = 1usize;
        while sample(count)?.0 < 2.0 && count < cap {
            count = (count * 2).min(cap);
        }
        for _ in 0..n_runs {
            let (duration, _) = sample(count)?;
            batch_ms.push(duration);
            times_ms.push(duration / count as f64);
        }
    }

    let (_, final_tensors) = sample(1)?;
    let final_values = if measure_only {
        Vec::new()
    } else {
        export_outputs(rt, &final_tensors, device_ordinal)?
    };
    Ok(EagerCase {
        times_ms,
        batch_ms,
        initial,
        final_values,
    })
}

/// The same loss as [`build_loss`], computed through an eager session.
fn eager_forward(
    session: &mut EagerSession<'_>,
    loss: &LossKind,
    wrt: &EagerTensor,
    rhs: Option<&EagerTensor>,
) -> tenferro_ad::error::Result<EagerTensor> {
    match *loss {
        LossKind::SvdS { .. } => {
            let Svd { s, .. } = session.svd(wrt)?;
            session.reduce_sum(&s, Some(&[0]))
        }
        LossKind::Qr { .. } => {
            let Qr { q, r } = session.qr(wrt)?;
            let q_sum = session.reduce_sum(&q, Some(&[0, 1]))?;
            let r_sum = session.reduce_sum(&r, Some(&[0, 1]))?;
            session.add(&q_sum, &r_sum)
        }
        LossKind::Eigh { .. } => {
            let Eigh { values: w, .. } = session.eigh(wrt)?;
            session.reduce_sum(&w, Some(&[0]))
        }
        LossKind::Lu { .. } => {
            let Lu { l, u, .. } = session.lu(wrt)?;
            let l_sum = session.reduce_sum(&l, Some(&[0, 1]))?;
            let u_sum = session.reduce_sum(&u, Some(&[0, 1]))?;
            session.add(&l_sum, &u_sum)
        }
        LossKind::Solve { .. } => {
            let x = session.solve(wrt, rhs.expect("solve fixture carries a rhs"))?;
            session.reduce_sum(&x, Some(&[0, 1]))
        }
    }
}

fn export_outputs(
    runtime: &CudaRuntime,
    outputs: &[Tensor],
    device_ordinal: usize,
) -> Result<Vec<Value>, String> {
    outputs
        .iter()
        .map(|value| {
            let placement = value.placement();
            let device = placement
                .device
                .as_ref()
                .ok_or("AD output has no CUDA placement")?;
            if device.kind != DeviceKind::Gpu(GpuBackendKind::Cuda)
                || device.ordinal != device_ordinal
                || !value.is_backend_buffer()
            {
                return Err("AD output CPU fallback or wrong CUDA device".into());
            }
            let host = download_tensor(runtime, value)
                .map_err(|e| format!("verification download: {e}"))?;
            let data = host
                .as_slice::<f64>()
                .map_err(|e| format!("verification dtype: {e}"))?;
            if data.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite AD output".into());
            }
            Ok(json!({"shape":host.shape(),"dtype":"f64","values_col_major":data}))
        })
        .collect()
}

#[derive(Clone, Copy)]
enum LossKind {
    SvdS {
        matrix_seed: u64,
    },
    Qr {
        matrix_seed: u64,
    },
    Eigh {
        matrix_seed: u64,
    },
    Lu {
        matrix_seed: u64,
    },
    Solve {
        matrix_seed: u64,
        rhs_seed: u64,
        rhs_cols: usize,
    },
}

fn parse_loss(
    loss: &str,
    matrix_seed: u64,
    rhs_seed: u64,
    rhs_cols: usize,
) -> Result<LossKind, String> {
    Ok(match loss {
        "grad_sum_svd_s" => LossKind::SvdS { matrix_seed },
        "grad_sum_qr" => LossKind::Qr { matrix_seed },
        "grad_sum_eigh" => LossKind::Eigh { matrix_seed },
        "grad_sum_lu" => LossKind::Lu { matrix_seed },
        "grad_sum_solve" => LossKind::Solve {
            matrix_seed,
            rhs_seed,
            rhs_cols,
        },
        other => return Err(format!("unsupported loss: {other}")),
    })
}

fn build_ad_outputs(
    phase: &str,
    n: usize,
    loss: &LossKind,
    rt: &CudaRuntime,
) -> Result<Vec<TracedTensor>, String> {
    // The loss, its input and the AD seed all belong to one trace context.
    let trace = TraceContext::new();
    let (output, wrt) = build_loss(&trace, n, loss, rt)?;
    match phase {
        "jvp" => {
            let tangent_seed = tangent_seed(loss.matrix_seed());
            let tangent =
                upload_traced(&trace, rt, &[n, n], data_for_shape(&[n, n], tangent_seed))?;
            let out = jvp(&output, &wrt, &tangent).map_err(|e| format!("jvp: {e}"))?;
            Ok(vec![output, out])
        }
        "vjp" => {
            let cotangent = upload_traced(&trace, rt, &[], vec![1.0])?;
            let out = vjp(&output, &wrt, &cotangent).map_err(|e| format!("vjp: {e}"))?;
            Ok(vec![output, out])
        }
        other => Err(format!("unsupported phase: {other}")),
    }
}

impl LossKind {
    fn matrix_seed(self) -> u64 {
        match self {
            Self::SvdS { matrix_seed }
            | Self::Qr { matrix_seed }
            | Self::Eigh { matrix_seed }
            | Self::Lu { matrix_seed }
            | Self::Solve { matrix_seed, .. } => matrix_seed,
        }
    }
}

fn build_loss(
    trace: &TraceContext,
    n: usize,
    loss: &LossKind,
    rt: &CudaRuntime,
) -> Result<(TracedTensor, TracedTensor), String> {
    match *loss {
        LossKind::SvdS { matrix_seed } => {
            let a = upload_traced(trace, rt, &[n, n], well_conditioned_matrix(n, matrix_seed))?;
            let Svd { s, .. } = a.svd().map_err(|e| format!("svd: {e}"))?;
            let out = s
                .reduce_sum(Some(&[0]))
                .map_err(|e| format!("reduce: {e}"))?;
            Ok((out, a))
        }
        LossKind::Qr { matrix_seed } => {
            let a = upload_traced(trace, rt, &[n, n], well_conditioned_matrix(n, matrix_seed))?;
            let Qr { q, r } = a.qr().map_err(|e| format!("qr: {e}"))?;
            let q_sum = q
                .reduce_sum(Some(&[0, 1]))
                .map_err(|e| format!("reduce: {e}"))?;
            let r_sum = r
                .reduce_sum(Some(&[0, 1]))
                .map_err(|e| format!("reduce: {e}"))?;
            let loss = (&q_sum + &r_sum).map_err(|e| format!("add: {e}"))?;
            Ok((loss, a))
        }
        LossKind::Eigh { matrix_seed } => {
            let a = upload_traced(trace, rt, &[n, n], spd_matrix(n, matrix_seed))?;
            let Eigh { values: w, .. } = a.eigh().map_err(|e| format!("eigh: {e}"))?;
            let out = w
                .reduce_sum(Some(&[0]))
                .map_err(|e| format!("reduce: {e}"))?;
            Ok((out, a))
        }
        LossKind::Lu { matrix_seed } => {
            let a = upload_traced(trace, rt, &[n, n], well_conditioned_matrix(n, matrix_seed))?;
            let Lu { l, u, .. } = a.lu().map_err(|e| format!("lu: {e}"))?;
            let l_sum = l
                .reduce_sum(Some(&[0, 1]))
                .map_err(|e| format!("reduce: {e}"))?;
            let u_sum = u
                .reduce_sum(Some(&[0, 1]))
                .map_err(|e| format!("reduce: {e}"))?;
            let loss = (&l_sum + &u_sum).map_err(|e| format!("add: {e}"))?;
            Ok((loss, a))
        }
        LossKind::Solve {
            matrix_seed,
            rhs_seed,
            rhs_cols,
        } => {
            let a = upload_traced(trace, rt, &[n, n], spd_matrix(n, matrix_seed))?;
            let b = upload_traced(
                trace,
                rt,
                &[n, rhs_cols],
                data_for_shape(&[n, rhs_cols], rhs_seed),
            )?;
            let x = a.solve(&b).map_err(|e| format!("solve: {e}"))?;
            let out = x
                .reduce_sum(Some(&[0, 1]))
                .map_err(|e| format!("reduce: {e}"))?;
            Ok((out, a))
        }
    }
}

fn upload_traced(
    trace: &TraceContext,
    rt: &CudaRuntime,
    shape: &[usize],
    data: Vec<f64>,
) -> Result<TracedTensor, String> {
    let cpu = tensor_f64(shape, data);
    let gpu = upload_tensor(rt, &cpu).map_err(|e| format!("upload: {e}"))?;
    trace
        .from_tensor_concrete_shape(gpu)
        .map_err(|e| format!("trace input: {e}"))
}

fn ad_context() -> &'static AdContext {
    static AD_CONTEXT: OnceLock<AdContext> = OnceLock::new();
    AD_CONTEXT.get_or_init(|| {
        AdContext::builder()
            .with_semantic_extension_rules(
                tenferro_linalg::semantic_ad_rules()
                    .expect("tenferro-linalg semantic AD rules should register"),
            )
            .expect("tenferro-linalg semantic AD rules should merge")
            .build()
            .expect("tenferro AD context should build")
    })
}

fn jvp(
    output: &TracedTensor,
    wrt: &TracedTensor,
    tangent: &TracedTensor,
) -> tenferro_ad::error::Result<TracedTensor> {
    ad_context().jvp(output, wrt, tangent)
}

fn vjp(
    output: &TracedTensor,
    wrt: &TracedTensor,
    cotangent: &TracedTensor,
) -> tenferro_ad::error::Result<TracedTensor> {
    ad_context().vjp(output, wrt, cotangent)
}

fn cuda_runtime_with_extensions(engine: &CudaEngine) -> Result<Runtime, String> {
    let engine_id = engine.runtime_engine_id().clone();
    let mut builder = Runtime::builder();
    builder
        .register_engine(
            cuda_runtime_engine_registration(engine).map_err(|e| format!("CUDA engine: {e}"))?,
        )
        .map_err(|e| format!("register CUDA engine: {e}"))?;
    builder
        .install_extension_module(
            tenferro_einsum::extension_module::<CudaEngine>(engine_id.clone())
                .map_err(|e| format!("einsum extension: {e}"))?,
        )
        .map_err(|e| format!("install einsum extension: {e}"))?;
    builder
        .install_extension_module(
            tenferro_linalg::extension_module::<CudaEngine>(engine_id)
                .map_err(|e| format!("linalg extension: {e}"))?,
        )
        .map_err(|e| format!("install linalg extension: {e}"))?;
    builder
        .build()
        .map_err(|e| format!("build CUDA runtime: {e}"))
}

fn sync_runtime(rt: &CudaRuntime) -> Result<(), String> {
    rt.synchronize()
        .map_err(|e| format!("cuda synchronize: {e}"))
}

fn timing_stats(times_ms: &[f64]) -> (f64, f64, f64, f64, f64) {
    let mut sorted = times_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let first = times_ms[0];
    let median = if n % 2 == 0 {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };
    let min_t = sorted[0];
    let p95 = sorted[((0.95 * n as f64) as usize).min(n - 1)];
    let q1 = sorted[n / 4];
    let q3 = sorted[(3 * n) / 4];
    (first, median, min_t, p95, q3 - q1)
}

fn classify_linalg_ad_error(msg: &str) -> (&'static str, String) {
    if msg.contains("shape mismatch") && msg.contains("rhs=[]") {
        (
            "unsupported",
            "CUDA trace linalg AD graphs use scalar-vector mul patterns that require \
             broadcast semantics; the CUDA elementwise mul path does not yet match CPU \
             scalar broadcast for 0-D tensors"
                .to_string(),
        )
    } else if msg.contains("insufficient pending-resource budget") {
        // At n=4096 the cuSOLVER workspace (411 MB for svd, 541 MB for eigh)
        // exceeds the CUDA runtime's pending budget, which is fixed by its
        // default configuration. That is a capability limit of this runtime,
        // not a measurement that failed: record it as unsupported with the
        // size that hit it, instead of retrying the same case every week.
        (
            "unsupported",
            format!("the CUDA runtime's pending-resource budget cannot admit the decomposition workspace at this size: {msg}"),
        )
    } else {
        ("runtime_failed", msg.to_string())
    }
}

#[allow(clippy::too_many_arguments)]
fn stub(
    suite_id: &str,
    problem: &serde_yaml::Value,
    backend: &str,
    device_ordinal: usize,
    status: &str,
    reason: &str,
    _ts: &str,
    _bc: Option<&str>,
    _tc: Option<&str>,
) -> Value {
    json!({
        "schema_version": 1,
        "suite_id": suite_id,
        "problem_id": problem["id"].as_str().unwrap_or(""),
        "op": problem["op"].as_str().unwrap_or(""),
        "backend": backend,
        "status": status,
        "timing": {
            "warmup_runs": 0, "timed_runs": 0,
            "compile_time_ms": null, "first_run_ms": null, "median_ms": null,
            "min_ms": null, "p95_ms": null, "iqr_ms": null,
            "timing_scope": "steady_state_host_api_plus_device_sync"
        },
        "performance": { "tflops": null, "effective_bandwidth_gbps": null, "peak_memory_bytes": null },
        "verification": verification_mode::unchecked_verification(
            "skipped",
            verification_mode::resolved_mode(problem),
            reason,
        ),
        "execution": {
            "device": "cuda", "device_ordinal": device_ordinal,
            "execution_path": "phase2-measured-tenferro-cuda-trace-linalg-ad",
            "synchronization": "not executed",
            "layout": layout_str(problem), "dtype": dtype_str(problem),
            "notes": problem["notes"].as_str(),
            "unsupported_reason": reason
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn ok_record(
    suite_id: &str,
    problem: &serde_yaml::Value,
    backend: &str,
    device_ordinal: usize,
    n_warmup: usize,
    n_runs: usize,
    stats: (f64, f64, f64, f64, f64),
    _ts: &str,
    _bc: Option<&str>,
    _tc: Option<&str>,
) -> Value {
    let (first, median, min_t, p95, iqr) = stats;
    let rtol = problem["verify"]["rtol"].as_f64().unwrap_or(1e-5);
    let atol = problem["verify"]["atol"].as_f64().unwrap_or(1e-8);
    json!({
        "schema_version": 1,
        "suite_id": suite_id,
        "problem_id": problem["id"].as_str().unwrap_or(""),
        "op": problem["op"].as_str().unwrap_or(""),
        "backend": backend,
        "status": "ok",
        "timing": {
            "warmup_runs": n_warmup,
            "timed_runs": n_runs,
            "compile_time_ms": null,
            "first_run_ms": first,
            "median_ms": median,
            "min_ms": min_t,
            "p95_ms": p95,
            "iqr_ms": iqr,
            "timing_scope": "steady_state_host_api_plus_device_sync"
        },
        "performance": { "tflops": null, "effective_bandwidth_gbps": null, "peak_memory_bytes": null },
        "verification": {
            "status": "passed",
            "reference_backend": null,
            "max_abs_error": null,
            "max_rel_error": null,
            "residual": null,
            "rtol": rtol,
            "atol": atol,
            "reason": null
        },
        "execution": {
            "device": "cuda",
            "device_ordinal": device_ordinal,
            "execution_path": "phase2-measured-tenferro-cuda-trace-linalg-ad",
            "synchronization": "tenferro-rs explicit synchronize without result download",
            "layout": layout_str(problem),
            "dtype": dtype_str(problem),
            "notes": problem["notes"].as_str(),
            "unsupported_reason": null
        }
    })
}

fn layout_str(problem: &serde_yaml::Value) -> String {
    json_field_str(problem.get("layout").unwrap_or(&serde_yaml::Value::Null))
}

fn dtype_str(problem: &serde_yaml::Value) -> String {
    json_field_str(problem.get("dtype").unwrap_or(&serde_yaml::Value::Null))
}

fn json_field_str(value: &serde_yaml::Value) -> String {
    serde_json::to_string(&serde_json::to_value(value).unwrap_or(serde_json::Value::Null))
        .unwrap_or_else(|_| "{}".to_string())
}

fn tensor_f64(shape: &[usize], data: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data)
        .expect("benchmark shape/data length should match")
}

fn data_for_shape(shape: &[usize], seed: u64) -> Vec<f64> {
    let len: usize = shape.iter().product();
    (0..len)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(seed.wrapping_mul(1442695040888963407));
            ((x % 1024) as f64 - 512.0) / 512.0
        })
        .collect()
}

fn well_conditioned_matrix(n: usize, seed: u64) -> Vec<f64> {
    let mut data = data_for_shape(&[n, n], seed);
    for j in 0..n {
        for i in 0..n {
            data[i + n * j] *= 0.05;
        }
        data[j + n * j] += 1.0 + j as f64 / n.max(1) as f64;
    }
    data
}

/// The `spd` fixture: `BᵀB + I` for the well-conditioned `B`.
///
/// The product is one BLAS-shaped GEMM rather than a triple loop, because at
/// n=4096 the fixture is 137 GFLOP and this suite pays it once per arm and once
/// more for its CPU reference. See `spd_from_base`.
fn spd_matrix(n: usize, seed: u64) -> Vec<f64> {
    spd_from_base(&well_conditioned_matrix(n, seed), n)
}

const TANGENT_SEED_OFFSET: u64 = 1_000;

fn tangent_seed(matrix_seed: u64) -> u64 {
    matrix_seed.wrapping_add(TANGENT_SEED_OFFSET)
}

fn yaml_usize(v: &serde_yaml::Value, default: usize) -> usize {
    v.as_u64().unwrap_or(default as u64) as usize
}

fn yaml_u64(v: &serde_yaml::Value, default: u64) -> u64 {
    v.as_u64().unwrap_or(default)
}

fn yaml_str<'a>(v: &'a serde_yaml::Value, default: &'a str) -> &'a str {
    v.as_str().unwrap_or(default)
}

fn git_commit(path: &str) -> Option<String> {
    std::process::Command::new("git")
        .args(["-C", path, "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn utc_timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    format!("{secs}")
}

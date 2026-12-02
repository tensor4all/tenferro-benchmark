//! #2771: eager leaf import of an owned, compact host payload.
//!
//! `EagerRuntime::variable_from` / `constant_from` (and their
//! `EagerSession` variants) take an owned, compact host `Tensor` and import it
//! as a leaf. Before tenferro-rs #2860 the import duplicated that payload to
//! keep it as the leaf's semantic value, so a 401 KB f32 leaf allocated one
//! more 401 KB buffer inside the call. The timed operation is the import of a
//! payload built before the clock, and a separate counting pass reports the
//! host bytes the import itself allocates. The reference arm builds the same
//! payload from a copied host slice, the baseline the issue compares against.

use super::*;

/// One row of `cpu/perf_issues` (`kind = "eager_leaf_import"`).
pub(super) fn run(p: &Value, timing: &Timing) -> Result<CaseOutcome> {
    let rows = param_usize(p, "rows")?;
    let cols = param_usize(p, "cols")?;
    let op = param_str(p, "op")?;
    let arm = param_str(p, "arm")?;
    if !matches!(op, "variable_from" | "constant_from") {
        return Err(format!("unknown eager leaf import op {op}").into());
    }
    let n = rows * cols;
    let shape = vec![rows, cols];
    let data = values_f32(n, 2771);
    let payload_bytes = n * std::mem::size_of::<f32>();
    let runtime = Arc::new(EagerRuntime::new()?);
    let import = |runtime: &Arc<EagerRuntime>, payload: Tensor| -> Result<EagerTensor> {
        Ok(if op == "variable_from" {
            runtime.variable_from(payload)?
        } else {
            runtime.constant_from(payload)?
        })
    };
    let timer = if op == "variable_from" {
        vec![
            "EagerRuntime::variable_from on a prepared owned payload",
            "the import's own payload handling (the copy #2860 removes)",
        ]
    } else {
        vec![
            "EagerRuntime::constant_from on a prepared owned payload",
            "the import's own payload handling (the copy #2860 removes)",
        ]
    };
    match arm {
        "owned-import" => {
            // Correctness first: the imported leaf must read the payload back.
            let leaf = import(
                &runtime,
                Tensor::from_vec_col_major(shape.clone(), data.clone())?,
            )?;
            let error = check_tol(
                leaf.value()?
                    .as_slice::<f32>()?
                    .iter()
                    .zip(&data)
                    .map(|(got, want)| rel_error(*got as f64, *want as f64))
                    .fold(0.0f64, f64::max),
                1e-7,
                "imported eager leaf",
            )?;
            drop(leaf);
            // Counter pass: the payloads are built outside the counted region, so
            // the bytes left are the import's own (one payload-sized buffer per
            // import before #2860, metadata only after it).
            let repeats = 8usize;
            let payloads = (0..repeats)
                .map(|_| Tensor::from_vec_col_major(shape.clone(), data.clone()))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let (_, allocations, bytes) = count_allocations(|| {
                let mut leaves = Vec::with_capacity(repeats);
                for payload in payloads {
                    leaves.push(import(&runtime, payload)?);
                }
                black_box(&leaves);
                Ok(())
            })?;
            let mut batch = |count: usize| -> Result<u128> {
                // Payload tensors are built before the clock; the import consumes them.
                let mut payloads = Vec::with_capacity(count);
                for _ in 0..count {
                    payloads.push(Tensor::from_vec_col_major(shape.clone(), data.clone())?);
                }
                let mut leaves = Vec::with_capacity(count);
                let start = Instant::now();
                for payload in payloads {
                    leaves.push(import(&runtime, payload)?);
                }
                let elapsed = start.elapsed().as_nanos();
                black_box(&leaves);
                Ok(elapsed)
            };
            let measurement = measure_batches(timing, payload_bytes, &mut batch)?;
            Ok(CaseOutcome {
                max_rel_error: error,
                measurement: Some(measurement),
                timer,
                outside_timer: vec![
                    "eager runtime construction",
                    "fixture and payload construction (before each batch's clock)",
                    "correctness_check",
                ],
                extra: json!({
                    "op": op,
                    "rows": rows,
                    "cols": cols,
                    "payload_bytes": payload_bytes,
                    "host_allocations_per_import": allocations as f64 / repeats as f64,
                    "host_allocated_bytes_per_import": bytes as f64 / repeats as f64,
                    "allocated_bytes_over_payload": bytes as f64 / repeats as f64
                        / payload_bytes as f64,
                    "counter_source": "counting global allocator in this process, payloads built \
                                       outside the counted region",
                    "unavailable": ["pooled buffer reuse (invisible to the host allocator)"],
                }),
            })
        }
        "payload-build" => {
            // The issue's baseline: build the same payload from a copied host slice.
            let built = Tensor::from_vec_col_major(shape.clone(), data.clone())?;
            let error = check_tol(
                built
                    .as_slice::<f32>()?
                    .iter()
                    .zip(&data)
                    .map(|(got, want)| rel_error(*got as f64, *want as f64))
                    .fold(0.0f64, f64::max),
                1e-7,
                "payload tensor",
            )?;
            drop(built);
            let measurement = measure(timing, payload_bytes, || {
                Ok(Tensor::from_vec_col_major(shape.clone(), data.clone())?)
            })?;
            Ok(CaseOutcome {
                max_rel_error: error,
                measurement: Some(measurement),
                timer: vec![
                    "Tensor::from_vec_col_major on a copied host slice",
                    "the payload build the issue compares the import against",
                ],
                outside_timer: vec!["fixture construction", "correctness_check"],
                extra: json!({
                    "op": op,
                    "rows": rows,
                    "cols": cols,
                    "payload_bytes": payload_bytes,
                }),
            })
        }
        other => Err(format!("unknown eager_leaf_import arm {other}").into()),
    }
}

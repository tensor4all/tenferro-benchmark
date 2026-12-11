//! #551: the n30m14 sampled-einsum circuit on the CPU (tenferro-rs #2675).
//!
//! One case is one evaluation of the sampled einsum at `bitstrings` samples:
//! prepare the plan (untimed, it is a function of the samples) and time
//! `SampledEinsumPlan::execute`. The plan's own report gives the planned peak
//! live temporaries, and `/proc/self/status` gives the process high-water mark,
//! which is the peak-memory column the issue asks for. Amplitudes are checked
//! against the fixture's dense reference outside the timer.
//!
//! The operand values live in `data/instances/sampled_einsum/n30m14/` (see the
//! README there for provenance); nothing is generated, so the run is comparable
//! with the upstream measurements of the same export.

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use num_complex::{Complex32, Complex64};
use serde::Deserialize;
use serde_json::{json, Value};
use tenferro_einsum::{
    EinsumOptimize, EinsumOptions, EinsumSubscripts, SampleOptions, SampledEinsumPlan,
    SampledStepKind, SampledStepReport, Samples,
};
use tenferro_tensor::Tensor;

type BoxError = Box<dyn Error + Send + Sync>;
type Result<T> = std::result::Result<T, BoxError>;

const DEFAULT_FIXTURE: &str = "data/instances/sampled_einsum/n30m14";

/// The exporter's `network.json`: the contraction, its samples and the
/// reference amplitudes (`scripts/export_circuit.py` upstream).
#[derive(Deserialize)]
struct Export {
    inputs: Vec<Vec<u32>>,
    output: Vec<u32>,
    path: Vec<[usize; 2]>,
    bitstrings: Vec<String>,
    reference: Vec<[f64; 2]>,
    tree_complexity: Vec<f64>,
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

fn param_usize(params: &Value, key: &str) -> Option<usize> {
    params.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

/// `(fidelity, max |a - b| / max |b|)`, the exporter's own comparison.
fn compare(a: &[Complex64], b: &[Complex64]) -> (f64, f64) {
    let dot: Complex64 = a.iter().zip(b).map(|(x, y)| y.conj() * x).sum();
    let na: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    let nb: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    let max_b = b.iter().map(|x| x.norm()).fold(0.0, f64::max);
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max);
    let fidelity = if na > 0.0 && nb > 0.0 {
        dot.norm_sqr() / (na * nb)
    } else {
        0.0
    };
    (fidelity, if max_b > 0.0 { max_diff / max_b } else { 0.0 })
}

/// The `kind` a plan step emits, and the chunk count that goes beside it (only
/// a pair step has one).
///
/// The kind is the step kind alone (`pairs`, not `pairs/4_chunks`): the chunk
/// count is a separate field, so a declaration can name a kind the schema
/// enumerates and a pair-dominant plan can be written down and matched
/// (schemas/benchmark-suite.schema.json). `SampledStepKind` is
/// `#[non_exhaustive]`; an unrecognized variant fails loudly rather than
/// emitting a kind the schema rejects.
fn dominant_kind(kind: &SampledStepKind) -> Result<(&'static str, Option<usize>)> {
    match kind {
        SampledStepKind::Dense => Ok(("dense", None)),
        SampledStepKind::OneSided => Ok(("one_sided", None)),
        SampledStepKind::FullProduct => Ok(("full_product", None)),
        SampledStepKind::OuterSelect => Ok(("outer_select", None)),
        SampledStepKind::Pairs { chunks } => Ok(("pairs", Some(*chunks))),
        other => Err(format!(
            "unsupported SampledStepKind variant {other:?}: update dominant_kind and \
             schemas/benchmark-suite.schema.json"
        )
        .into()),
    }
}

/// One plan step as the suite's `geometry.dominant` object.
fn dominant_step_json(index: usize, step: &SampledStepReport) -> Result<Value> {
    let (kind, chunks) = dominant_kind(&step.kind)?;
    let mut dominant = json!({
        "step": index,
        "kind": kind,
        "rows_left": step.rows_left,
        "rows_right": step.rows_right,
        "rows": step.rows,
        "out_elements": step.out_elements,
        "flops": step.flops,
    });
    if let Some(chunks) = chunks {
        dominant["chunks"] = json!(chunks);
    }
    Ok(dominant)
}

/// Process high-water RSS in GiB, or `None` where the kernel does not expose it.
fn peak_rss_gib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024.0 / (1u64 << 30) as f64);
        }
    }
    None
}

/// The exporter's path is SSA (step `k` turns nodes `a`, `b` into node
/// `n_inputs + k`); `EinsumOptimize::Path` takes positions in the shrinking
/// live list, so map one onto the other.
fn ssa_path_to_positions(path: &[[usize; 2]], n_inputs: usize) -> Result<Vec<(usize, usize)>> {
    let mut live: Vec<usize> = (0..n_inputs).collect();
    let mut positions = Vec::with_capacity(path.len());
    for (step, &[a, b]) in path.iter().enumerate() {
        let left = live
            .iter()
            .position(|&node| node == a)
            .ok_or_else(|| -> BoxError {
                format!("path step {step} names a dead node {a}").into()
            })?;
        let right = live
            .iter()
            .position(|&node| node == b)
            .ok_or_else(|| -> BoxError {
                format!("path step {step} names a dead node {b}").into()
            })?;
        positions.push((left, right));
        let (high, low) = if left > right {
            (left, right)
        } else {
            (right, left)
        };
        live.remove(high);
        live.remove(low);
        live.push(n_inputs + step);
    }
    Ok(positions)
}

fn main() -> Result<()> {
    let case_id = arg("--case").ok_or("--case is required")?;
    let params: Value = serde_json::from_str(&arg("--params").ok_or("--params is required")?)?;
    let threads = arg("--threads")
        .and_then(|v| v.parse().ok())
        .or_else(|| param_usize(&params, "threads"))
        .unwrap_or(1)
        .max(1);
    let fixture = params
        .get("fixture")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_FIXTURE);
    let dtype = params.get("dtype").and_then(Value::as_str).unwrap_or("c64");
    if !matches!(dtype, "c64" | "c128") {
        return Err(format!("dtype must be c64 or c128, not {dtype}").into());
    }
    // The executor path the row measures. Only v0 (the gathering composition) is
    // selectable at this tenferro-rs pin: the gather-free v1 of #2675 shipped its
    // plan (`sampled/jobs.rs`) but not a public selector, so the suite declares
    // those rows and never reaches this binary with them. Refusing here keeps a
    // gather-free row from being silently measured as a gather row.
    let execution = params
        .get("execution")
        .and_then(Value::as_str)
        .unwrap_or("gather");
    if execution != "gather" {
        return Err(format!(
            "execution {execution} is not selectable at this tenferro-rs pin: \
             SampledEinsumPlan exposes only the gathering v0 executor (tenferro-rs#2675 v1 \
             has a plan, not a public path)"
        )
        .into());
    }
    let qubits = param_usize(&params, "qubits");
    let cycles = param_usize(&params, "cycles");
    let warmups = param_usize(&params, "warmups").unwrap_or(1);
    let runs = param_usize(&params, "runs").unwrap_or(3).max(1);
    // `--plan-only` prints what the plan is and exits before running it. The
    // suite's declared geometry is a statement about the plan, and this is how
    // it is obtained and re-checked without spending the execution (the
    // 1000-bitstring plan is the case that matters: at v0's rate the execution
    // is hours, whereas planning takes milliseconds).
    let plan_only = flag("--plan-only");

    let export: Export =
        serde_json::from_str(&std::fs::read_to_string(format!("{fixture}/network.json"))?)?;
    let bytes = std::fs::read(format!("{fixture}/tensors.bin"))?;

    // Setup: operands from the exporter's complex128 blocks, cast for c64.
    let mut offset = 0usize;
    let mut operands: Vec<Tensor> = Vec::with_capacity(export.inputs.len());
    for labels in &export.inputs {
        let len = 1usize << labels.len();
        let shape = vec![2usize; labels.len()];
        let block = |offset: usize, k: usize| -> Result<(f64, f64)> {
            let at = offset + 16 * k;
            let re = f64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
            let im = f64::from_le_bytes(bytes[at + 8..at + 16].try_into().expect("8 bytes"));
            Ok((re, im))
        };
        let tensor = if dtype == "c64" {
            let mut data = Vec::with_capacity(len);
            for k in 0..len {
                let (re, im) = block(offset, k)?;
                data.push(Complex32::new(re as f32, im as f32));
            }
            Tensor::from_vec_col_major(shape, data)?
        } else {
            let mut data = Vec::with_capacity(len);
            for k in 0..len {
                let (re, im) = block(offset, k)?;
                data.push(Complex64::new(re, im));
            }
            Tensor::from_vec_col_major(shape, data)?
        };
        offset += 16 * len;
        operands.push(tensor);
    }
    if offset != bytes.len() {
        return Err(format!(
            "tensors.bin is {} bytes but the inputs consumed {offset}",
            bytes.len()
        )
        .into());
    }

    // Samples: the first n bitstrings, all output labels sampled.
    let n = param_usize(&params, "bitstrings")
        .unwrap_or(export.bitstrings.len())
        .min(export.bitstrings.len());
    let labels = export.output.clone();
    if let Some(qubits) = qubits {
        if qubits != labels.len() {
            return Err(format!(
                "qubits {qubits} does not match the export's {} output labels",
                labels.len()
            )
            .into());
        }
    }
    let mut values = vec![0usize; n * labels.len()];
    for (s, bits) in export.bitstrings.iter().take(n).enumerate() {
        for (j, c) in bits.chars().enumerate() {
            values[s + n * j] = usize::from(c == '1');
        }
    }
    let samples = Samples::new(labels, n, values);

    // The circuit has more labels than text notation can name, so the spec is
    // the exporter's integer subscripts; `Samples` uses the same id space.
    let subscripts = EinsumSubscripts {
        inputs: export.inputs.clone(),
        output: export.output.clone(),
    };
    let path = ssa_path_to_positions(&export.path, export.inputs.len())?;
    let options = SampleOptions::default()
        .einsum(EinsumOptions::default().optimize(EinsumOptimize::Path(path)));

    let mut engine = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    let refs: Vec<&Tensor> = operands.iter().collect();

    // Setup: the plan depends on the samples, not on the operand values.
    let started = Instant::now();
    let plan = SampledEinsumPlan::prepare(&refs, &subscripts, &samples, &options)?;
    let plan_seconds = started.elapsed().as_secs_f64();

    // The plan's own report: the step geometry the suite declares and the
    // planned peak. It is a function of the samples, known before anything runs.
    let report = plan.report();
    let elem_bytes = if dtype == "c64" { 8.0 } else { 16.0 };
    let peak_gib_planned = report.peak_elements as f64 * elem_bytes / (1u64 << 30) as f64;
    let pair_steps = report
        .steps
        .iter()
        .filter(|step| matches!(step.kind, SampledStepKind::Pairs { .. }))
        .count();
    // The dominant step is the one with the most multiply-adds; its geometry is
    // what the suite declares (tenferro-rs#2756's histogram).
    let dominant = report
        .steps
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.flops
                .partial_cmp(&b.flops)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, step)| dominant_step_json(index, step))
        .transpose()?;

    if plan_only {
        println!(
            "{}",
            json!({
                "case_id": case_id,
                "fixture": fixture,
                "execution": execution,
                "qubits": qubits,
                "cycles": cycles,
                "threads": threads,
                "bitstrings": n,
                "dtype": dtype,
                "operands": operands.len(),
                "labels": export.output.len(),
                "path_pairs": report.pairs.len(),
                "steps": report.steps.len(),
                "pair_steps": pair_steps,
                "dominant_step": dominant,
                "plan_seconds": plan_seconds,
                "total_flops": report.total_flops,
                "peak_elements": report.peak_elements,
                "peak_gib_planned": peak_gib_planned,
                "peak_rss_gib": peak_rss_gib(),
                "tree_complexity": export.tree_complexity,
                "plan_only": true,
            })
        );
        return Ok(());
    }

    // Correctness (untimed): the amplitudes against the exporter's reference.
    let amplitude_values = |y: &Tensor| -> Result<Vec<Complex64>> {
        Ok(if dtype == "c64" {
            y.as_slice::<Complex32>()?
                .iter()
                .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect()
        } else {
            y.as_slice::<Complex64>()?.to_vec()
        })
    };
    let checked = plan.execute(&refs, &mut engine)?;
    let amps = amplitude_values(&checked)?;
    let expected: Vec<Complex64> = export
        .reference
        .iter()
        .take(n)
        .map(|p| Complex64::new(p[0], p[1]))
        .collect();
    let (fidelity, max_rel_diff) = compare(&amps, &expected);
    if !(fidelity > 0.999_999 && max_rel_diff < 1.0e-4) {
        return Err(format!(
            "amplitudes do not match the reference: fidelity {fidelity:.12}, max rel diff {max_rel_diff:e}"
        )
        .into());
    }

    // Timed: the declared operation, outputs retained until after the clock.
    // `execute_with_stats` reports the peak the executor actually held and the
    // rows it gathered, which is the counter that tells v0 from v1.
    for _ in 0..warmups {
        black_box(plan.execute(&refs, &mut engine)?);
    }
    let mut seconds = Vec::with_capacity(runs);
    let mut kept = Vec::with_capacity(runs);
    let mut stats = None;
    for _ in 0..runs {
        let started = Instant::now();
        let (y, run_stats) = plan.execute_with_stats(&refs, &mut engine)?;
        let elapsed = started.elapsed().as_secs_f64();
        kept.push(y);
        seconds.push(elapsed);
        stats = Some(run_stats);
    }
    black_box(&kept);

    let stats = stats.unwrap_or_default();
    let peak_gib_executed = stats.peak_elements as f64 * elem_bytes / (1u64 << 30) as f64;
    let mut sorted = seconds.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];

    println!(
        "{}",
        json!({
            "case_id": case_id,
            "fixture": fixture,
            "execution": execution,
            "qubits": qubits,
            "cycles": cycles,
            "threads": threads,
            "bitstrings": n,
            "dtype": dtype,
            "operands": operands.len(),
            "labels": export.output.len(),
            "path_pairs": report.pairs.len(),
            "steps": report.steps.len(),
            "pair_steps": pair_steps,
            "dominant_step": dominant,
            "plan_seconds": plan_seconds,
            "seconds": seconds,
            "median_seconds": median,
            "total_flops": report.total_flops,
            "peak_elements": report.peak_elements,
            "peak_gib_planned": peak_gib_planned,
            "executed_peak_elements": stats.peak_elements,
            "executed_peak_gib": peak_gib_executed,
            "gathered_rows": stats.gathered_rows,
            "chunks": stats.chunks,
            "peak_rss_gib": peak_rss_gib(),
            "fidelity": fidelity,
            "max_rel_diff": max_rel_diff,
            "tree_complexity": export.tree_complexity,
            "correctness_status": "passed",
        })
    );
    Ok(())
}

#[cfg(test)]
mod dominant_step_tests {
    //! The emitted `geometry.dominant` object against the suite schema.
    //!
    //! `schemas/benchmark-suite.schema.json` closes `geometry.dominant` and
    //! enumerates its `kind`, so the emitter has to write `pairs` with the chunk
    //! count beside it: a `pairs/4_chunks` kind would be a pair-dominant row no
    //! declaration could name or match. The check is against the schema file
    //! itself, so adding a key here without adding it there fails.

    use super::*;

    fn schema() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("schemas/benchmark-suite.schema.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("read the suite schema"))
            .expect("parse the suite schema")
    }

    fn dominant_schema(schema: &Value) -> &Value {
        &schema["$defs"]["sampled_einsum"]["properties"]["geometry"]["properties"]["dominant"]
    }

    fn assert_matches_dominant_schema(emitted: &Value, dominant: &Value) {
        let properties = dominant["properties"]
            .as_object()
            .expect("geometry.dominant has properties");
        let required = dominant["required"]
            .as_array()
            .expect("geometry.dominant has required");
        let kinds = properties["kind"]["enum"]
            .as_array()
            .expect("geometry.dominant.kind is an enum");

        assert_eq!(
            dominant["additionalProperties"],
            json!(false),
            "geometry.dominant is expected to stay closed"
        );
        let fields = emitted.as_object().expect("a JSON object");
        for req in required {
            let req_key = req.as_str().expect("required entry is a string");
            assert!(
                fields.contains_key(req_key),
                "required key {req_key} missing from emitted dominant step"
            );
        }
        for (key, value) in fields {
            let prop = properties
                .get(key)
                .unwrap_or_else(|| panic!("{key} is not a property of geometry.dominant"));
            if let Some(ty) = prop.get("type").and_then(Value::as_str) {
                match ty {
                    "integer" => assert!(
                        value.is_u64() || value.is_i64(),
                        "{key} must be an integer, got {value}"
                    ),
                    "number" => assert!(value.is_number(), "{key} must be a number, got {value}"),
                    other => panic!("unexpected schema type {other} for {key}"),
                }
            }
            if let Some(min) = prop.get("minimum").and_then(Value::as_f64) {
                let got = value
                    .as_f64()
                    .unwrap_or_else(|| panic!("{key} must be numeric for minimum check"));
                assert!(got >= min, "{key}={got} is below schema minimum {min}");
            }
        }
        let kind = emitted["kind"].as_str().expect("kind is a string");
        assert!(
            kinds.iter().any(|allowed| allowed.as_str() == Some(kind)),
            "{kind} is not in the geometry.dominant.kind enum"
        );
        assert_eq!(
            emitted.get("chunks").is_some(),
            kind == "pairs",
            "chunks must be present if and only if kind is pairs"
        );
    }

    #[test]
    fn a_pair_step_is_kind_pairs_with_its_chunk_count_beside_it() {
        assert_eq!(
            dominant_kind(&SampledStepKind::Pairs { chunks: 4 }).unwrap(),
            ("pairs", Some(4))
        );
        assert_eq!(
            dominant_kind(&SampledStepKind::Dense).unwrap(),
            ("dense", None)
        );
        assert_eq!(
            dominant_kind(&SampledStepKind::OneSided).unwrap(),
            ("one_sided", None)
        );
        assert_eq!(
            dominant_kind(&SampledStepKind::FullProduct).unwrap(),
            ("full_product", None)
        );
        assert_eq!(
            dominant_kind(&SampledStepKind::OuterSelect).unwrap(),
            ("outer_select", None)
        );
    }

    #[test]
    fn emitted_dominant_steps_match_schema_properties_and_constraints() {
        let schema = schema();
        let dominant = dominant_schema(&schema);

        // A tiny sampled einsum: the point is the shape of the emitted object,
        // not the plan (the suite's own geometry is checked from Python against
        // `--plan-only`).
        let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
        let b = Tensor::from_vec_col_major(vec![3, 4], vec![1.0_f64; 12]).unwrap();
        let samples = Samples::new([u32::from(b'i'), u32::from(b'k')], 2, vec![0, 1, 1, 2]);
        let plan =
            SampledEinsumPlan::prepare(&[&a, &b], "ij,jk->ik", &samples, &SampleOptions::default())
                .unwrap();

        let mut seen = 0usize;
        for (index, step) in plan.report().steps.iter().enumerate() {
            let emitted = dominant_step_json(index, step).unwrap();
            assert_matches_dominant_schema(&emitted, dominant);
            seen += 1;
        }
        assert!(seen > 0, "the plan reported no steps");
    }

    #[test]
    fn pair_step_dominant_json_emits_kind_pairs_and_chunks() {
        let schema = schema();
        let dominant = dominant_schema(&schema);

        // Force a real `SampledStepKind::Pairs { chunks }` step so the `chunks`
        // insertion in `dominant_step_json` is exercised against a plan report.
        let a = Tensor::from_vec_col_major(vec![2, 2, 4, 3], vec![1.0_f64; 48]).unwrap();
        let b = Tensor::from_vec_col_major(vec![2, 3, 2, 3], vec![1.0_f64; 36]).unwrap();
        let (i, k) = (u32::from(b'i'), u32::from(b'k'));
        let samples = Samples::new([i, k], 5, vec![0, 3, 1, 2, 2, 0, 1, 1, 0, 1]);
        let options = SampleOptions::default()
            .max_chunk_elements(80)
            .outer_select_ratio(0.0);
        let plan =
            SampledEinsumPlan::prepare(&[&a, &b], "axiy,xykc->axiykc", &samples, &options).unwrap();

        let (index, step) = plan
            .report()
            .steps
            .iter()
            .enumerate()
            .find(|(_, step)| matches!(step.kind, SampledStepKind::Pairs { .. }))
            .expect("expected a Pairs step from the forced plan");
        let SampledStepKind::Pairs { chunks } = step.kind else {
            unreachable!()
        };
        assert!(chunks >= 2, "expected multiple chunks, got {chunks}");

        let emitted = dominant_step_json(index, step).unwrap();
        assert_eq!(emitted["kind"], json!("pairs"));
        assert_eq!(emitted["chunks"], json!(chunks));
        assert_matches_dominant_schema(&emitted, dominant);
    }
}

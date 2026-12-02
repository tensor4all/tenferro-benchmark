//! #551: the n30m14 sampled-einsum circuit on CUDA.
//!
//! The same case as `benchmark_cpu_sampled_einsum`, on a device: the operands
//! are uploaded once (outside the clock), `SampledEinsumPlan::execute` runs on
//! the CUDA engine, and the timed region ends with a device synchronize. The
//! result is downloaded only after the clock, for the amplitude check against
//! the exporter's dense reference.
//!
//! The issue that asked for this suite (#551) allows the GPU row to land before
//! the device path works, as an explicit red row. This binary reports what the
//! engine actually does, so a row is either measured or fails with the engine's
//! own error instead of pretending to be unsupported.

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use num_complex::{Complex32, Complex64};
use serde::Deserialize;
use serde_json::{json, Value};
use tenferro_einsum::{
    EinsumOptimize, EinsumOptions, EinsumSubscripts, SampleOptions, SampledEinsumPlan, Samples,
};
use tenferro_gpu::cuda::{download_tensor, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::Tensor;

type BoxError = Box<dyn Error + Send + Sync>;
type Result<T> = std::result::Result<T, BoxError>;

const DEFAULT_FIXTURE: &str = "data/instances/sampled_einsum/n30m14";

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

fn param_usize(params: &Value, key: &str) -> Option<usize> {
    params
        .get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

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

/// The exporter's path is SSA (step `k` produces node `n_inputs + k`);
/// `EinsumOptimize::Path` takes positions in the shrinking live list.
fn ssa_path_to_positions(path: &[[usize; 2]], n_inputs: usize) -> Result<Vec<(usize, usize)>> {
    let mut live: Vec<usize> = (0..n_inputs).collect();
    let mut positions = Vec::with_capacity(path.len());
    for (step, &[a, b]) in path.iter().enumerate() {
        let left = live
            .iter()
            .position(|&node| node == a)
            .ok_or_else(|| -> BoxError { format!("path step {step} names a dead node {a}").into() })?;
        let right = live
            .iter()
            .position(|&node| node == b)
            .ok_or_else(|| -> BoxError { format!("path step {step} names a dead node {b}").into() })?;
        positions.push((left, right));
        let (high, low) = if left > right { (left, right) } else { (right, left) };
        live.remove(high);
        live.remove(low);
        live.push(n_inputs + step);
    }
    Ok(positions)
}

fn main() -> Result<()> {
    let case_id = arg("--case").ok_or("--case is required")?;
    let params: Value = serde_json::from_str(&arg("--params").ok_or("--params is required")?)?;
    let ordinal = param_usize(&params, "device_ordinal").unwrap_or(0);
    let fixture = params
        .get("fixture")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_FIXTURE);
    let dtype = params.get("dtype").and_then(Value::as_str).unwrap_or("c64");
    if !matches!(dtype, "c64" | "c128") {
        return Err(format!("dtype must be c64 or c128, not {dtype}").into());
    }
    let warmups = param_usize(&params, "warmups").unwrap_or(1);
    let runs = param_usize(&params, "runs").unwrap_or(3).max(1);

    let export: Export =
        serde_json::from_str(&std::fs::read_to_string(format!("{fixture}/network.json"))?)?;
    let bytes = std::fs::read(format!("{fixture}/tensors.bin"))?;

    // Setup: host operands from the exporter's complex128 blocks.
    let mut offset = 0usize;
    let mut host: Vec<Tensor> = Vec::with_capacity(export.inputs.len());
    for labels in &export.inputs {
        let len = 1usize << labels.len();
        let shape = vec![2usize; labels.len()];
        let block = |offset: usize, k: usize| -> (f64, f64) {
            let at = offset + 16 * k;
            let re = f64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
            let im = f64::from_le_bytes(bytes[at + 8..at + 16].try_into().expect("8 bytes"));
            (re, im)
        };
        let tensor = if dtype == "c64" {
            let mut data = Vec::with_capacity(len);
            for k in 0..len {
                let (re, im) = block(offset, k);
                data.push(Complex32::new(re as f32, im as f32));
            }
            Tensor::from_vec_col_major(shape, data)?
        } else {
            let mut data = Vec::with_capacity(len);
            for k in 0..len {
                let (re, im) = block(offset, k);
                data.push(Complex64::new(re, im));
            }
            Tensor::from_vec_col_major(shape, data)?
        };
        offset += 16 * len;
        host.push(tensor);
    }
    if offset != bytes.len() {
        return Err(format!(
            "tensors.bin is {} bytes but the inputs consumed {offset}",
            bytes.len()
        )
        .into());
    }

    let n = param_usize(&params, "bitstrings")
        .unwrap_or(export.bitstrings.len())
        .min(export.bitstrings.len());
    let labels = export.output.clone();
    let mut values = vec![0usize; n * labels.len()];
    for (s, bits) in export.bitstrings.iter().take(n).enumerate() {
        for (j, c) in bits.chars().enumerate() {
            values[s + n * j] = usize::from(c == '1');
        }
    }
    let samples = Samples::new(labels, n, values);

    let subscripts = EinsumSubscripts {
        inputs: export.inputs.clone(),
        output: export.output.clone(),
    };
    let path = ssa_path_to_positions(&export.path, export.inputs.len())?;
    let options = SampleOptions::default()
        .einsum(EinsumOptions::default().optimize(EinsumOptimize::Path(path)));

    // Setup: engine, upload, plan. None of this is timed.
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(u32::try_from(ordinal)?))?;
    let rt = engine.runtime().clone();
    let mut device: Vec<Tensor> = Vec::with_capacity(host.len());
    for tensor in &host {
        device.push(upload_tensor(&rt, tensor)?);
    }
    rt.synchronize()?;
    let refs: Vec<&Tensor> = device.iter().collect();

    let started = Instant::now();
    let plan = SampledEinsumPlan::prepare(&refs, &subscripts, &samples, &options)?;
    let plan_seconds = started.elapsed().as_secs_f64();

    // Correctness (untimed): run once, synchronize, download, compare.
    let checked = plan.execute(&refs, &mut engine)?;
    rt.synchronize()?;
    let checked = download_tensor(&rt, &checked)?;
    let amps: Vec<Complex64> = if dtype == "c64" {
        checked
            .as_slice::<Complex32>()?
            .iter()
            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect()
    } else {
        checked.as_slice::<Complex64>()?.to_vec()
    };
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

    // Timed: the declared operation plus the device synchronize that waits for it.
    for _ in 0..warmups {
        let y = plan.execute(&refs, &mut engine)?;
        rt.synchronize()?;
        black_box(y);
    }
    let mut seconds = Vec::with_capacity(runs);
    let mut kept = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = Instant::now();
        let y = plan.execute(&refs, &mut engine)?;
        rt.synchronize()?;
        seconds.push(started.elapsed().as_secs_f64());
        kept.push(y);
    }
    black_box(&kept);

    let report = plan.report();
    let elem_bytes = if dtype == "c64" { 8.0 } else { 16.0 };
    let peak_gib_planned = report.peak_elements as f64 * elem_bytes / (1u64 << 30) as f64;
    let mut sorted = seconds.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];

    println!(
        "{}",
        json!({
            "case_id": case_id,
            "fixture": fixture,
            "device": format!("cuda:{ordinal}"),
            "bitstrings": n,
            "dtype": dtype,
            "operands": host.len(),
            "labels": export.output.len(),
            "path_pairs": report.pairs.len(),
            "plan_seconds": plan_seconds,
            "seconds": seconds,
            "median_seconds": median,
            "total_flops": report.total_flops,
            "peak_elements": report.peak_elements,
            "peak_gib_planned": peak_gib_planned,
            "fidelity": fidelity,
            "max_rel_diff": max_rel_diff,
            "tree_complexity": export.tree_complexity,
            "correctness_status": "passed",
        })
    );
    Ok(())
}

//! Standard operation rows for APIs previously measured only in perf_issues.
use super::*;

pub(super) const SUITE: &str = "cpu/neural_public_api";
const ELEMENTWISE_NAMES: &[&str] = &["erf", "sigmoid", "silu", "softplus", "gelu", "gelu_tanh"];
const AXIS_CASES: &[(&str, &str, &str)] = &[
    ("reduce_mean_contiguous_axis", "reduce_mean", "contiguous_axis"),
    ("reduce_mean_strided_axis", "reduce_mean", "strided_axis"),
    ("softmax_contiguous_axis", "softmax", "contiguous_axis"),
    ("softmax_strided_axis", "softmax", "strided_axis"),
    ("log_softmax_contiguous_axis", "log_softmax", "contiguous_axis"),
    ("log_softmax_strided_axis", "log_softmax", "strided_axis"),
    ("masked_softmax_contiguous_axis", "masked_softmax", "contiguous_axis"),
    ("masked_softmax_strided_axis", "masked_softmax", "strided_axis"),
    ("layer_norm_contiguous_axis", "layer_norm", "contiguous_axis"),
    ("layer_norm_strided_axis", "layer_norm", "strided_axis"),
    ("rms_norm_contiguous_axis", "rms_norm", "contiguous_axis"),
    ("rms_norm_strided_axis", "rms_norm", "strided_axis"),
    ("take_along_axis_contiguous_axis", "take_along_axis", "contiguous_axis"),
    ("take_along_axis_strided_axis", "take_along_axis", "strided_axis"),
];

fn split_case_name(name: &str) -> (&str, Option<&str>) {
    if let Some(op) = name.strip_suffix("_contiguous_axis") {
        (op, Some("contiguous_axis"))
    } else if let Some(op) = name.strip_suffix("_strided_axis") {
        (op, Some("strided_axis"))
    } else {
        (name, None)
    }
}

pub(super) fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for shape in ["1024x64", "4096x256"] {
        for &name in ELEMENTWISE_NAMES {
            out.push(Case {
                suite: SUITE,
                benchmark: name,
                dtype: "f32",
                shape,
                notes: "public session API; normalization eps=1e-5; affine=none; gelu=exact gelu_tanh=approximate; capture=inactive; tracked=false",
                run: unused,
            });
        }
        for &(name, _op, layout_class) in AXIS_CASES {
            let notes = if layout_class == "contiguous_axis" {
                "public session API; layout_class=contiguous_axis; col_major_axis=0; normalization eps=1e-5; affine=none; capture=inactive; tracked=false"
            } else {
                "public session API; layout_class=strided_axis; col_major_axis=1; normalization eps=1e-5; affine=none; capture=inactive; tracked=false"
            };
            out.push(Case {
                suite: SUITE,
                benchmark: name,
                dtype: "f32",
                shape,
                notes,
                run: unused,
            });
        }
    }
    out
}

fn unused(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    Err(tenferro_tensor::Error::unsupported(
        "followup",
        "use explicit setup sampler",
    ))
}

struct Fixture {
    x: Tensor,
    mask: Tensor,
    indices: Tensor,
    /// Outer slice count (m) and reduction length (n).
    m: usize,
    n: usize,
    /// Operated axis in column-major layout (0 for contiguous_axis, 1 for strided_axis).
    axis: isize,
}

impl Fixture {
    fn new(m: usize, n: usize, layout_class: Option<&str>) -> tenferro_tensor::Result<Self> {
        let base_data = (0..m * n)
            .map(|p| {
                (0.75 * pseudo_value(p, 1) + ((p % m * 13 + p / m * 7) % 31) as f64 / 32.0 - 0.5)
                    as f32
            })
            .collect::<Vec<_>>();
        let base_mask = data_bool(m * n);
        let base_indices = data_i64(m * n, n);
        if layout_class == Some("contiguous_axis") {
            // Transpose [m, n] -> [n, m] in col-major so axis 0 has length n and stride 1,
            // matching row-major [m, n] along dim=1 (m outer slices of length n).
            let mut data_t = vec![0.0_f32; m * n];
            let mut mask_t = vec![false; m * n];
            let mut indices_t = vec![0_i64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let src = i + m * j;
                    let dst = j + n * i;
                    data_t[dst] = base_data[src];
                    mask_t[dst] = base_mask[src];
                    indices_t[dst] = base_indices[src];
                }
            }
            Ok(Self {
                x: Tensor::from_vec_col_major([n, m], data_t)?,
                mask: Tensor::from_vec_col_major([n, m], mask_t)?,
                indices: Tensor::from_vec_col_major([n, m], indices_t)?,
                m,
                n,
                axis: 0,
            })
        } else {
            Ok(Self {
                x: Tensor::from_vec_col_major([m, n], base_data)?,
                mask: Tensor::from_vec_col_major([m, n], base_mask)?,
                indices: Tensor::from_vec_col_major([m, n], base_indices)?,
                m,
                n,
                axis: 1,
            })
        }
    }

    fn expected(&self, op: &str) -> BenchResult<Vec<f64>> {
        let x = self.x.as_slice::<f32>()?;
        let mask = self.mask.as_slice::<bool>()?;
        let indices = self.indices.as_slice::<i64>()?;
        let m = self.m;
        let n = self.n;
        let scalar = |x: f64| match op {
            "erf" => libm::erf(x),
            "sigmoid" => 1.0 / (1.0 + (-x).exp()),
            "silu" => x / (1.0 + (-x).exp()),
            "softplus" => x.exp().ln_1p(),
            "gelu" => 0.5 * x * (1.0 + libm::erf(x / 2.0_f64.sqrt())),
            _ => {
                0.5 * x
                    * (1.0
                        + (std::f64::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
            }
        };
        if matches!(
            op,
            "erf" | "sigmoid" | "silu" | "softplus" | "gelu" | "gelu_tanh"
        ) {
            return Ok(x.iter().map(|&v| scalar(f64::from(v))).collect());
        }
        let idx = |i: usize, j: usize| if self.axis == 0 { j + n * i } else { i + m * j };
        if op == "take_along_axis" {
            let mut out = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..n {
                    let pos = idx(i, j);
                    let target = indices[pos] as usize;
                    out[pos] = f64::from(x[idx(i, target)]);
                }
            }
            return Ok(out);
        }
        let mut out = vec![0.0; if op == "reduce_mean" { m } else { m * n }];
        for i in 0..m {
            let mean = (0..n).map(|j| f64::from(x[idx(i, j)])).sum::<f64>() / n as f64;
            if op == "reduce_mean" {
                out[i] = mean;
                continue;
            }
            if matches!(op, "layer_norm" | "rms_norm") {
                let center = if op == "layer_norm" { mean } else { 0.0 };
                let variance = (0..n)
                    .map(|j| (f64::from(x[idx(i, j)]) - center).powi(2))
                    .sum::<f64>()
                    / n as f64;
                for j in 0..n {
                    out[idx(i, j)] = (f64::from(x[idx(i, j)]) - center) / (variance + 1e-5).sqrt();
                }
            } else {
                let included = |j: usize| op != "masked_softmax" || mask[idx(i, j)];
                let maximum = (0..n)
                    .filter(|&j| included(j))
                    .map(|j| f64::from(x[idx(i, j)]))
                    .fold(f64::NEG_INFINITY, f64::max);
                let denom = (0..n)
                    .filter(|&j| included(j))
                    .map(|j| (f64::from(x[idx(i, j)]) - maximum).exp())
                    .sum::<f64>();
                for j in 0..n {
                    out[idx(i, j)] = if !included(j) {
                        0.0
                    } else if op == "log_softmax" {
                        f64::from(x[idx(i, j)]) - maximum - denom.ln()
                    } else {
                        (f64::from(x[idx(i, j)]) - maximum).exp() / denom
                    };
                }
            }
        }
        Ok(out)
    }
}

fn validate(out: &Tensor, expected: &[f64]) -> BenchResult<()> {
    let actual = out.as_slice::<f32>()?;
    if actual.len() != expected.len() {
        return Err("unexpected neural output length".into());
    }
    let mut residual = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        if !a.is_finite() {
            return Err("non-finite neural output".into());
        }
        residual = residual.max((f64::from(a) - e).abs() / (1.0 + e.abs()));
    }
    if residual > 2e-5 {
        return Err(format!("neural relative residual={residual}").into());
    }
    Ok(())
}

fn direct_op(f: &Fixture, op: &str, s: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
    let axis = f.axis;
    match op {
        "erf" => f.x.erf(s),
        "sigmoid" => f.x.sigmoid(s),
        "silu" => f.x.silu(s),
        "softplus" => f.x.softplus(s),
        "gelu" => f.x.gelu(s),
        "gelu_tanh" => f.x.gelu_tanh(s),
        "reduce_mean" => f.x.reduce_mean(Some(&[axis]), s),
        "softmax" => f.x.softmax(axis, s),
        "log_softmax" => f.x.log_softmax(axis, s),
        "masked_softmax" => f.x.masked_softmax(&f.mask, axis, s),
        "layer_norm" => f.x.layer_norm(axis, None, None, 1e-5, s),
        "rms_norm" => f.x.rms_norm(axis, None, None, 1e-5, s),
        _ => f.x.take_along_axis(&f.indices, axis, s),
    }
}

fn eager_op(
    op: &str,
    axis: isize,
    x: &EagerTensor,
    mask: &EagerTensor,
    indices: &EagerTensor,
    s: &mut tenferro_ad::EagerSession<'_>,
) -> tenferro_ad::Result<EagerTensor> {
    match op {
        "erf" => s.erf(x),
        "sigmoid" => s.sigmoid(x),
        "silu" => s.silu(x),
        "softplus" => s.softplus(x),
        "gelu" => s.gelu(x),
        "gelu_tanh" => s.gelu_tanh(x),
        "reduce_mean" => s.reduce_mean(x, Some(&[axis])),
        "softmax" => s.softmax(x, axis),
        "log_softmax" => s.log_softmax(x, axis),
        "masked_softmax" => s.masked_softmax(x, mask, axis),
        "layer_norm" => s.layer_norm(x, axis, None, None, 1e-5),
        "rms_norm" => s.rms_norm(x, axis, None, None, 1e-5),
        _ => s.take_along_axis(x, indices, axis),
    }
}

fn timed(
    args: &Args,
    backend: &mut CpuEngine,
    case: &Case,
    eager: bool,
) -> BenchResult<(f64, f64)> {
    let mut shape = case.shape.split('x').map(str::parse::<usize>);
    let m = shape.next().unwrap()?;
    let n = shape.next().unwrap()?;
    let (op, layout_class) = split_case_name(case.benchmark);
    let fixture = Fixture::new(m, n, layout_class)?;
    let expected = fixture.expected(op)?;
    let count = if m == 1024 { 64 } else { 8 };
    if !eager {
        backend.with_backend_session(|s| -> BenchResult<_> {
            validate(&direct_op(&fixture, op, s)?, &expected)?;
            candidates::sample_count(args, count, || direct_op(&fixture, op, s))
        })?
    } else {
        let runtime = EagerRuntime::new()?;
        let mut engine = cpu_backend()?;
        let _guard = runtime.no_grad();
        let x = runtime.constant_from(fixture.x.duplicate()?)?;
        let mask = runtime.constant_from(fixture.mask.duplicate()?)?;
        let indices = runtime.constant_from(fixture.indices.duplicate()?)?;
        let axis = fixture.axis;
        runtime.with_eager_session(&mut engine, |s| -> BenchResult<_> {
            let output = eager_op(op, axis, &x, &mask, &indices, s)?;
            validate(
                output
                    .tensor_read()
                    .as_tensor()
                    .ok_or("eager output not materialized")?,
                &expected,
            )?;
            candidates::sample_count(args, count, || {
                eager_op(op, axis, &x, &mask, &indices, s)
            })
        })
    }
}

pub(super) fn emit(
    writer: &mut impl Write,
    args: &Args,
    backend: &mut CpuEngine,
    case: &Case,
) -> BenchResult<()> {
    if args.execution_filter.runs_direct() {
        candidates::row(
            writer,
            args,
            case,
            "tenferro-direct",
            timed(args, backend, case, false),
        )?;
        candidates::row(
            writer,
            args,
            case,
            "tenferro-eager",
            timed(args, backend, case, true),
        )?;
    }
    if args.execution_filter.runs_trace() {
        candidates::row(writer,args,case,"tenferro-trace",Err("unsupported: compiled trace cannot borrow the entered session; per-call execution setup excluded".into()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neural_public_operations_match_scalar_references() -> BenchResult<()> {
        let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(1))?;
        backend.with_backend_session(|s| -> BenchResult<()> {
            let f_ew = Fixture::new(7, 9, None)?;
            for &op in ELEMENTWISE_NAMES {
                validate(&direct_op(&f_ew, op, s)?, &f_ew.expected(op)?)?;
            }
            for &(_name, op, layout_class) in AXIS_CASES {
                let f = Fixture::new(7, 9, Some(layout_class))?;
                validate(&direct_op(&f, op, s)?, &f.expected(op)?)?;
            }
            Ok(())
        })?
    }
}

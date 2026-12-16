//! Isolated public elementwise, reduction and NN operations for issue #155.
use super::{Case, Result};
use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_runtime::{CoreOps, TracedTensor};
use tenferro_tensor::{CompareDir, Engine, Tensor};

fn axes(case: &Case) -> Option<Vec<isize>> {
    if case.full_reduction {
        None
    } else {
        Some(vec![case.col_major_axis(1)])
    }
}

fn direction(case: &Case) -> Result<CompareDir> {
    Ok(match case.compare_direction.as_str() {
        "" | "gt" => CompareDir::Gt,
        "eq" => CompareDir::Eq,
        "lt" => CompareDir::Lt,
        "le" => CompareDir::Le,
        "ge" => CompareDir::Ge,
        value => return Err(format!("unknown comparison direction {value}").into()),
    })
}

pub(super) fn direct(
    case: &Case,
    inputs: &[Tensor],
    s: &mut dyn Engine,
    args: super::structural::Arguments<'_>,
) -> Result<Tensor> {
    let x = &inputs[0];
    Ok(match case.op.as_str() {
        "scale_real" => x.scale_real(case.alpha.ok_or("missing scale factor")?, s)?,
        "scale_complex" => x.scale_complex(
            num_complex::Complex64::new(
                case.alpha.ok_or("missing real factor")?,
                case.beta.ok_or("missing imaginary factor")?,
            ),
            s,
        )?,
        "neg" => x.neg(s)?,
        "abs" => x.abs(s)?,
        "sign" => x.sign(s)?,
        "conj" => x.conj(s)?,
        "exp" => x.exp(s)?,
        "expm1" => x.expm1(s)?,
        "log" => x.log(s)?,
        "log1p" => x.log1p(s)?,
        "erf" => x.erf(s)?,
        "sin" => x.sin(s)?,
        "cos" => x.cos(s)?,
        "tanh" => x.tanh(s)?,
        "sqrt" => x.sqrt(s)?,
        "rsqrt" => x.rsqrt(s)?,
        "sigmoid" => x.sigmoid(s)?,
        "silu" => x.silu(s)?,
        "softplus" => x.softplus(s)?,
        "gelu" => x.gelu(s)?,
        "gelu_tanh" => x.gelu_tanh(s)?,
        "add" => x.add(&inputs[1], s)?,
        "sub" => x.sub(&inputs[1], s)?,
        "mul" => x.mul(&inputs[1], s)?,
        "div" => x.div(&inputs[1], s)?,
        "rem" => x.rem(&inputs[1], s)?,
        "pow" => x.pow(&inputs[1], s)?,
        "maximum" => x.maximum(&inputs[1], s)?,
        "minimum" => x.minimum(&inputs[1], s)?,
        "reduce_sum" => x.reduce_sum(axes(case).as_deref(), s)?,
        "reduce_prod" => x.reduce_prod(axes(case).as_deref(), s)?,
        "reduce_max" => x.reduce_max(axes(case).as_deref(), s)?,
        "reduce_min" => x.reduce_min(axes(case).as_deref(), s)?,
        "reduce_sum_squares" => x.reduce_sum_squares(axes(case).as_deref(), s)?,
        "reduce_mean" => x.reduce_mean(axes(case).as_deref(), s)?,
        "compare" => x.compare(&inputs[1], direction(case)?, s)?,
        "where_select" => inputs[2].where_select(x, &inputs[1], s)?,
        "clamp" => x.clamp(&inputs[1], &inputs[2], s)?,
        "softmax" => x.softmax(case.col_major_axis(1), s)?,
        "log_softmax" => x.log_softmax(case.col_major_axis(1), s)?,
        "masked_softmax" => x.masked_softmax(&inputs[1], case.col_major_axis(1), s)?,
        "masked_log_softmax" => x.masked_log_softmax(&inputs[1], case.col_major_axis(1), s)?,
        "layer_norm" => x.layer_norm(
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
            s,
        )?,
        "rms_norm" => x.rms_norm(
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
            s,
        )?,
        _ => return super::structural::direct(case, inputs, s, args),
    })
}
pub(super) fn eager(
    case: &Case,
    inputs: &[EagerTensor],
    s: &mut EagerSession<'_>,
    args: super::structural::Arguments<'_>,
) -> Result<EagerTensor> {
    let x = &inputs[0];
    Ok(match case.op.as_str() {
        "scale_real" => s.scale_real(x, case.alpha.ok_or("missing scale factor")?)?,
        "scale_complex" => s.scale_complex(
            x,
            num_complex::Complex64::new(
                case.alpha.ok_or("missing real factor")?,
                case.beta.ok_or("missing imaginary factor")?,
            ),
        )?,
        "neg" => s.neg(x)?,
        "abs" => s.abs(x)?,
        "sign" => s.sign(x)?,
        "conj" => s.conj(x)?,
        "exp" => s.exp(x)?,
        "expm1" => s.expm1(x)?,
        "log" => s.log(x)?,
        "log1p" => s.log1p(x)?,
        "erf" => s.erf(x)?,
        "sin" => s.sin(x)?,
        "cos" => s.cos(x)?,
        "tanh" => s.tanh(x)?,
        "sqrt" => s.sqrt(x)?,
        "rsqrt" => s.rsqrt(x)?,
        "sigmoid" => s.sigmoid(x)?,
        "silu" => s.silu(x)?,
        "softplus" => s.softplus(x)?,
        "gelu" => s.gelu(x)?,
        "gelu_tanh" => s.gelu_tanh(x)?,
        "add" => s.add(x, &inputs[1])?,
        "sub" => s.sub(x, &inputs[1])?,
        "mul" => s.mul(x, &inputs[1])?,
        "div" => s.div(x, &inputs[1])?,
        "rem" => s.rem(x, &inputs[1])?,
        "pow" => s.pow(x, &inputs[1])?,
        "maximum" => s.maximum(x, &inputs[1])?,
        "minimum" => s.minimum(x, &inputs[1])?,
        "reduce_sum" => s.reduce_sum(x, axes(case).as_deref())?,
        "reduce_prod" => s.reduce_prod(x, axes(case).as_deref())?,
        "reduce_max" => s.reduce_max(x, axes(case).as_deref())?,
        "reduce_min" => s.reduce_min(x, axes(case).as_deref())?,
        "reduce_sum_squares" => s.reduce_sum_squares(x, axes(case).as_deref())?,
        "reduce_mean" => s.reduce_mean(x, axes(case).as_deref())?,
        "compare" => s.compare(x, &inputs[1], direction(case)?)?,
        "where_select" => s.where_select(&inputs[2], x, &inputs[1])?,
        "clamp" => s.clamp(x, &inputs[1], &inputs[2])?,
        "softmax" => s.softmax(x, case.col_major_axis(1))?,
        "log_softmax" => s.log_softmax(x, case.col_major_axis(1))?,
        "masked_softmax" => s.masked_softmax(x, &inputs[1], case.col_major_axis(1))?,
        "masked_log_softmax" => s.masked_log_softmax(x, &inputs[1], case.col_major_axis(1))?,
        "layer_norm" => s.layer_norm(
            x,
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
        )?,
        "rms_norm" => s.rms_norm(
            x,
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
        )?,
        _ => return super::structural::eager(case, inputs, s, args),
    })
}

pub(super) fn trace(case: &Case, inputs: &[TracedTensor]) -> Result<TracedTensor> {
    let x = &inputs[0];
    Ok(match case.op.as_str() {
        "sigmoid" => x.sigmoid()?,
        "silu" => x.silu()?,
        "softplus" => x.softplus()?,
        "gelu" => x.gelu()?,
        "gelu_tanh" => x.gelu_tanh()?,
        "softmax" => x.softmax(case.col_major_axis(1))?,
        "log_softmax" => x.log_softmax(case.col_major_axis(1))?,
        "masked_softmax" => x.masked_softmax(&inputs[1], case.col_major_axis(1))?,
        "masked_log_softmax" => x.masked_log_softmax(&inputs[1], case.col_major_axis(1))?,
        "layer_norm" => x.layer_norm(
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
        )?,
        "rms_norm" => x.rms_norm(
            case.col_major_axis(1),
            case.normalization_weight.then(|| &inputs[1]),
            case.normalization_bias
                .then(|| &inputs[1 + usize::from(case.normalization_weight)]),
            1e-5,
        )?,
        op => return Err(format!("tenferro-cuda-trace: op={op} not implemented").into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_runtime::{GraphCompiler, TraceContext};
    use tenferro_tensor::DType;

    fn nn_case(op: &str, weight: bool, bias: bool) -> Case {
        serde_json::from_value(serde_json::json!({
            "id": op,
            "op": op,
            "n": 64,
            "inputs": [],
            "outputs": [],
            "rtol": 1e-4,
            "atol": 1e-4,
            "reference": "numpy",
            "normalization_weight": weight,
            "normalization_bias": bias
        }))
        .unwrap()
    }

    #[test]
    fn gpu_nn_trace_graphs_compile_for_all_ops() -> Result<()> {
        for op in [
            "sigmoid",
            "silu",
            "softplus",
            "gelu",
            "gelu_tanh",
            "softmax",
            "log_softmax",
            "masked_softmax",
            "masked_log_softmax",
            "layer_norm",
            "rms_norm",
        ] {
            let trace = TraceContext::new();
            let x = trace.input_concrete_shape(DType::F64, &[8, 8])?;
            let inputs = match op {
                "masked_softmax" | "masked_log_softmax" => {
                    vec![x, trace.input_concrete_shape(DType::Bool, &[8, 8])?]
                }
                _ => vec![x],
            };
            let case = nn_case(op, false, false);
            let out = super::trace(&case, &inputs)?;
            let refs: Vec<&TracedTensor> = inputs.iter().collect();
            let program = GraphCompiler::new().compile(&[&out], &refs)?;
            assert!(
                program.program().operations().len() > 0,
                "{op}: compiled graph should contain operations"
            );
        }
        for op in ["layer_norm", "rms_norm"] {
            for (weight, bias) in [(true, false), (false, true), (true, true)] {
                let trace = TraceContext::new();
                let mut inputs = vec![trace.input_concrete_shape(DType::F64, &[8, 8])?];
                if weight {
                    inputs.push(trace.input_concrete_shape(DType::F64, &[8])?);
                }
                if bias {
                    inputs.push(trace.input_concrete_shape(DType::F64, &[8])?);
                }
                let case = nn_case(op, weight, bias);
                let out = super::trace(&case, &inputs)?;
                let refs: Vec<&TracedTensor> = inputs.iter().collect();
                let program = GraphCompiler::new().compile(&[&out], &refs)?;
                assert!(program.program().operations().len() > 0);
            }
        }
        Ok(())
    }
}

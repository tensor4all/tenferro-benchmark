//! Focused adaptation of tenferro-rs 6f875a12 crates/tenferro-ad/benches/softmax_row.rs.
use std::{hint::black_box, time::Instant};
use tenferro_ad::{EagerRuntime, Tensor, TracedTensorAdExt};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

fn sample<T>(key: &str, steps: usize, mut run: impl FnMut() -> T) {
    let dry = std::env::args().nth(3).as_deref() == Some("--dry");
    let steps = if dry { 1 } else { steps };
    for _ in 0..if dry { 1 } else { 3 } {
        black_box(run());
    }
    let mut held = Vec::with_capacity(steps);
    for i in 0..if dry { 1 } else { 15 } {
        let start = Instant::now();
        for _ in 0..steps {
            held.push(black_box(run()));
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / steps as f64;
        held.clear();
        println!("{key},{i},{steps},{ns:.6}");
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let threads: usize = args[1].parse().unwrap();
    let cases = match args[2].as_str() {
        "short" => &[(16, 16, 0), (16, 16, 1), (8, 4096, 0)][..],
        "large" => &[(1024, 1024, 0), (1024, 1024, 1)][..],
        _ => panic!("unknown cell"),
    };
    let mut engine = CpuEngine::new(Pool::builder().threads(threads).build().unwrap());
    assert_eq!(engine.num_threads(), threads);
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap()).unwrap();
    let runtime = builder.build().unwrap();
    let eager = EagerRuntime::new().unwrap();
    for &(m, n, axis) in cases {
        let values = |step: f64| {
            Tensor::from_vec_col_major(vec![m, n], (0..m*n).map(|i| ((i as f64 * step).sin() * 3.0) as f32).collect()).unwrap()
        };
        let mask = || Tensor::from_vec_col_major(vec![m, n], (0..m*n).map(|i| i % 5 != 0).collect::<Vec<bool>>()).unwrap();
        let x = eager.variable_from(values(0.37)).unwrap();
        let em = eager.constant_from(mask()).unwrap();
        for form in ["log_softmax", "masked_softmax", "masked_log_softmax"] {
            let key = format!("{form},{m}x{n},{axis}");
            let steps = if m == 16 { 128 } else { 4 };
            eager.with_eager_session(&mut engine, |s| -> Result<(), tenferro_ad::Error> {
                sample(&format!("{key},eager_forward"), steps, || match form {
                    "log_softmax" => s.log_softmax(&x, axis),
                    "masked_softmax" => s.masked_softmax(&x, &em, axis),
                    _ => s.masked_log_softmax(&x, &em, axis),
                }.unwrap());
                Ok(())
            }).unwrap();
            if m == 8 { continue; }
            let trace = TraceContext::new();
            let leaf = |t| trace.from_tensor_concrete_shape(t).unwrap();
            let (xt, dyt, mt) = (leaf(values(0.37)), leaf(values(0.71)), leaf(mask()));
            let yt = match form {
                "log_softmax" => xt.log_softmax(axis),
                "masked_softmax" => xt.masked_softmax(&mt, axis),
                _ => xt.masked_log_softmax(&mt, axis),
            }.unwrap();
            let dxt = yt.vjp(&xt, &dyt).unwrap();
            for (mode, outputs) in [("traced_forward", vec![&yt]), ("traced_forward_backward", vec![&yt, &dxt])] {
                let program = GraphCompiler::new().compile(&outputs, &[]).unwrap();
                let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
                sample(&format!("{key},{mode}"), steps, || {
                    let engines: &mut [&mut dyn ExecutionEngine] = &mut [&mut engine];
                    runtime.run(engines, &prepared, &[]).unwrap()
                });
            }
        }
    }
}

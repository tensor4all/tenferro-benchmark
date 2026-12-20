use std::{hint::black_box, time::Instant};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorDot, TensorRead};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 1024;
    let prefix = std::env::args().nth(1).expect("CSV metadata prefix");
    let a = Tensor::from_vec_col_major(vec![N, N], vec![0.5_f64; N * N])?;
    let b = Tensor::from_vec_col_major(vec![N, N], vec![0.25_f64; N * N])?;
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let mut engine = CpuEngine::new(Pool::builder().threads(16).build()?);
    let threads = engine.num_threads();
    assert_eq!(threads, 16);
    let mut matmul = || {
        let lhs = TensorRead::from_tensor(&a);
        let rhs = TensorRead::from_tensor(&b);
        engine.dot_general_read(lhs, rhs, &config)
    };
    black_box(matmul()?); // Untimed warm-up, including first-use plan preparation.
    for rep in 1..=3 {
        let start = Instant::now();
        let product = matmul()?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(product.shape(), &[N, N], "wrong matmul shape in rep {rep}");
        // Each entry is exactly 1024 * 0.5 * 0.25.
        if let Some((index, value)) = product
            .as_slice::<f64>()?
            .iter()
            .enumerate()
            .find(|&(_, &value)| value != 128.0)
        {
            panic!(
                "wrong matmul value in rep {rep} at flat index {index}: {value}, expected 128.0"
            );
        }
        println!("{prefix},{N}x{N}x{N},{threads},{rep},{ms:.6}");
    }
    Ok(())
}

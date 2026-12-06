//! Thin compatibility shim over `GraphCompiler`'s compile entry points.
//!
//! tenferro-rs changed its compile API (#2962): the older revisions (for
//! example the pinned `d87a554ba`) have `compile(&output)` and
//! `compile_many(&outputs)`, while newer ones have only
//! `compile(outputs, inputs)`. `build.rs` probes the checked-out
//! `extern/tenferro-rs` for `pub fn compile_many` and sets
//! `cfg(tenferro_compile_many)` when it exists. Every harness call site goes
//! through this trait so one source tree builds against both.
//!
//! No behaviour change: on the new API an empty `inputs` slice means "the
//! program takes the live inputs the outputs use, in context order", which is
//! exactly what the old entry points did.

use tenferro_runtime::{CompiledGraph, DType, GraphCompiler, Result, TracedTensor};
use tenferro_tensor::Tensor;

/// Single-output and multi-output compile, independent of tenferro-rs revision.
pub trait GraphCompilerCompat {
    /// Compile one traced output (old `compile(&output)`).
    fn compile_output(&mut self, output: &TracedTensor) -> Result<CompiledGraph>;
    /// Compile several traced outputs into one program (old `compile_many`).
    fn compile_outputs(&mut self, outputs: &[&TracedTensor]) -> Result<CompiledGraph>;
    /// Compile one output with its inputs declared in order (old
    /// `compile_with_input_specs`, removed at main). The dtype and shape of each
    /// binding are validated by the old API; the new API takes them from the
    /// placeholders themselves (`input_concrete_shape`), which every call site
    /// here already builds with the same values.
    fn compile_output_with_specs(
        &mut self,
        output: &TracedTensor,
        bindings: &[(&TracedTensor, DType, &[usize])],
    ) -> Result<CompiledGraph>;
}

impl GraphCompilerCompat for GraphCompiler {
    #[cfg(tenferro_compile_many)]
    fn compile_output(&mut self, output: &TracedTensor) -> Result<CompiledGraph> {
        self.compile(output)
    }
    #[cfg(tenferro_compile_many)]
    fn compile_outputs(&mut self, outputs: &[&TracedTensor]) -> Result<CompiledGraph> {
        self.compile_many(outputs)
    }
    #[cfg(not(tenferro_compile_many))]
    fn compile_output(&mut self, output: &TracedTensor) -> Result<CompiledGraph> {
        self.compile(&[output], &[])
    }
    #[cfg(not(tenferro_compile_many))]
    fn compile_outputs(&mut self, outputs: &[&TracedTensor]) -> Result<CompiledGraph> {
        self.compile(outputs, &[])
    }
    #[cfg(tenferro_compile_with_input_specs)]
    fn compile_output_with_specs(
        &mut self,
        output: &TracedTensor,
        bindings: &[(&TracedTensor, DType, &[usize])],
    ) -> Result<CompiledGraph> {
        self.compile_with_input_specs(output, bindings)
    }
    #[cfg(not(tenferro_compile_with_input_specs))]
    fn compile_output_with_specs(
        &mut self,
        output: &TracedTensor,
        bindings: &[(&TracedTensor, DType, &[usize])],
    ) -> Result<CompiledGraph> {
        let inputs: Vec<&TracedTensor> = bindings.iter().map(|(input, _, _)| *input).collect();
        self.compile(&[output], &inputs)
    }
}

/// The packed LU factors as a positional list, independent of tenferro-rs
/// revision.
///
/// `LinalgBackend::lu_factor` returns `Vec<Tensor>` at older revisions (for
/// example the pinned `d87a554ba`) and the struct `LuFactor<Tensor>` at newer
/// ones. `build.rs` probes for `pub struct LuFactor<` and sets
/// `cfg(tenferro_lu_factor_struct)`. Both forms flatten to the same order,
/// `[packed_lu, pivots, parity]`.
pub trait LuFactorCompat {
    /// The factors as `[packed_lu, pivots, parity]`.
    fn into_tensors(self) -> Vec<Tensor>;
}

impl LuFactorCompat for Vec<Tensor> {
    fn into_tensors(self) -> Vec<Tensor> {
        self
    }
}

#[cfg(tenferro_lu_factor_struct)]
impl LuFactorCompat for tenferro_linalg::LuFactor<Tensor> {
    fn into_tensors(self) -> Vec<Tensor> {
        vec![self.packed_lu, self.pivots, self.parity]
    }
}

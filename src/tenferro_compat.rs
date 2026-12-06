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

use tenferro_runtime::{CompiledGraph, GraphCompiler, Result, TracedTensor};

/// Single-output and multi-output compile, independent of tenferro-rs revision.
pub trait GraphCompilerCompat {
    /// Compile one traced output (old `compile(&output)`).
    fn compile_output(&mut self, output: &TracedTensor) -> Result<CompiledGraph>;
    /// Compile several traced outputs into one program (old `compile_many`).
    fn compile_outputs(&mut self, outputs: &[&TracedTensor]) -> Result<CompiledGraph>;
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
}

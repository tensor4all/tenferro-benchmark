#!/usr/bin/env python3
"""Apply the T14 row-window markers and the published-arm Cargo.toml edits.

Usage: patch_sources.py <arm-dir> <before|after>

The marker patch is identical in both arms: benchmark_cpu_public_api prints
T14_BEGIN/T14_END around each selected case in its main loop (covering the
candidates and followups emitters too), and publication_gate prints the same
markers around each bench_row measurement.  The markers are on stderr and lie
outside the timed region.

For the before (published) arm only, the direct tenferro dependencies are
switched from path dependencies on extern/tenferro-rs to crates.io =0.19.1
(tenferro-cpu / tenferro-tensor / tenferro-linalg / tenferro-runtime /
tenferro-ad / tenferro-cpu-basic / tenferro-gpu) and the [patch.crates-io]
tenferro entries are removed, as in p403.3's released crate.  The
extern/tenferro-rs symlink is still present for build.rs's API probe.
"""
from pathlib import Path
import sys

arm = Path(sys.argv[1]).resolve()
side = sys.argv[2]
if side not in ("before", "after"):
    raise SystemExit("side must be before or after")

pub = arm / "src/bin/benchmark_cpu_public_api.rs"
text = pub.read_text()
old = """    for case in cases().into_iter().filter(|case| {
        let suite_matches = suite_filter
            .as_deref()
            .map_or(true, |suite| suite == case.suite);
        let benchmark_matches = benchmark_filter.as_deref().map_or(true, |benchmarks| {
            benchmarks.is_empty()
                || benchmarks
                    .split(',')
                    .any(|benchmark| benchmark == case.benchmark)
        });
        suite_matches && benchmark_matches
    }) {
        emit_case(
            &mut writer,
            &args,
            &mut backend,
            &case,
            attribution.as_mut(),
        )?;
    }
"""
new = """    for case in cases().into_iter().filter(|case| {
        let suite_matches = suite_filter
            .as_deref()
            .map_or(true, |suite| suite == case.suite);
        let benchmark_matches = benchmark_filter.as_deref().map_or(true, |benchmarks| {
            benchmarks.is_empty()
                || benchmarks
                    .split(',')
                    .any(|benchmark| benchmark == case.benchmark)
        });
        suite_matches && benchmark_matches
    }) {
        eprintln!(
            "T14_BEGIN\\t{}\\t{}\\t{}\\t{}\\t{}",
            case.suite, case.benchmark, case.dtype, args.num_threads, case.shape
        );
        emit_case(
            &mut writer,
            &args,
            &mut backend,
            &case,
            attribution.as_mut(),
        )?;
        eprintln!(
            "T14_END\\t{}\\t{}\\t{}\\t{}\\t{}",
            case.suite, case.benchmark, case.dtype, args.num_threads, case.shape
        );
    }
"""
if old not in text:
    raise SystemExit("benchmark_cpu_public_api.rs marker insertion point not found")
pub.write_text(text.replace(old, new, 1))

gate = arm / "src/bin/publication_gate.rs"
text = gate.read_text()
old = """    if !benchmark_filter_matches(op, phase) {
        return filtered_row(suite, op, phase, dtype, shape);
    }
    measure_eager_row(
        config,
        suite,
        op,
        phase,
        dtype,
        shape,
        setup,
        execute,
        "borrowed_session_outside_timing_for_primal",
        MAX_BATCH_OPERATIONS,
    )
}
"""
new = """    if !benchmark_filter_matches(op, phase) {
        return filtered_row(suite, op, phase, dtype, shape);
    }
    eprintln!("T14_BEGIN\\t{suite}\\t{op}\\t{dtype}\\t{shape}");
    let row = measure_eager_row(
        config,
        suite,
        op,
        phase,
        dtype,
        shape,
        setup,
        execute,
        "borrowed_session_outside_timing_for_primal",
        MAX_BATCH_OPERATIONS,
    );
    eprintln!("T14_END\\t{suite}\\t{op}\\t{dtype}\\t{shape}");
    row
}
"""
if old not in text:
    raise SystemExit("publication_gate.rs marker insertion point not found")
gate.write_text(text.replace(old, new, 1))

if side == "before":
    cargo = arm / "Cargo.toml"
    s = cargo.read_text()
    repl = {
        'tenferro-ad       = { path = "extern/tenferro-rs/crates/tenferro-ad" }':
            'tenferro-ad       = "=0.19.1"',
        'tenferro-linalg   = { path = "extern/tenferro-rs/crates/tenferro-linalg" }':
            'tenferro-linalg   = "=0.19.1"',
        'tenferro-runtime  = { path = "extern/tenferro-rs/crates/tenferro-runtime" }':
            'tenferro-runtime  = "=0.19.1"',
        'tenferro-tensor   = { path = "extern/tenferro-rs/crates/tenferro-tensor" }':
            'tenferro-tensor   = "=0.19.1"',
        'tenferro-gpu      = { path = "extern/tenferro-rs/crates/tenferro-gpu", optional = true }':
            'tenferro-gpu      = { version = "=0.19.1", optional = true }',
        'tenferro-cpu      = { path = "extern/tenferro-rs/crates/tenferro-cpu", optional = true }':
            'tenferro-cpu      = { version = "=0.19.1", optional = true }',
        'tenferro-cpu-basic = { path = "extern/tenferro-rs/crates/tenferro-cpu-basic" }':
            'tenferro-cpu-basic = "=0.19.1"',
    }
    for a, b in repl.items():
        if a not in s:
            raise SystemExit(f"Cargo.toml pattern missing: {a}")
        s = s.replace(a, b, 1)
    old_patch = '''[patch.crates-io]
tenferro-ad = { path = "extern/tenferro-rs/crates/tenferro-ad" }
tenferro-cpu = { path = "extern/tenferro-rs/crates/tenferro-cpu" }
tenferro-gpu = { path = "extern/tenferro-rs/crates/tenferro-gpu" }
tenferro-runtime = { path = "extern/tenferro-rs/crates/tenferro-runtime" }
tenferro-tensor = { path = "extern/tenferro-rs/crates/tenferro-tensor" }
'''
    if old_patch not in s:
        raise SystemExit("Cargo.toml [patch.crates-io] block missing")
    s = s.replace(old_patch, "", 1)
    cargo.write_text(s)

    mwe = arm / "mwe/cpu_followup/Cargo.toml"
    s = mwe.read_text()
    repl = {
        'tenferro-ad = { path = "../../extern/tenferro-rs/crates/tenferro-ad" }':
            'tenferro-ad = "=0.19.1"',
        'tenferro-cpu = { path = "../../extern/tenferro-rs/crates/tenferro-cpu" }':
            'tenferro-cpu = "=0.19.1"',
        'tenferro-tensor = { path = "../../extern/tenferro-rs/crates/tenferro-tensor" }':
            'tenferro-tensor = "=0.19.1"',
        'tenferro-runtime = { path = "../../extern/tenferro-rs/crates/tenferro-runtime" }':
            'tenferro-runtime = "=0.19.1"',
        'tenferro-linalg = { path = "../../extern/tenferro-rs/crates/tenferro-linalg", features = ["autodiff"] }':
            'tenferro-linalg = { version = "=0.19.1", features = ["autodiff"] }',
    }
    for a, b in repl.items():
        if a not in s:
            raise SystemExit(f"MWE Cargo.toml pattern missing: {a}")
        s = s.replace(a, b, 1)
    old_patch = '''[patch.crates-io]
tenferro-ad = { path = "../../extern/tenferro-rs/crates/tenferro-ad" }
tenferro-cpu = { path = "../../extern/tenferro-rs/crates/tenferro-cpu" }
tenferro-gpu = { path = "../../extern/tenferro-rs/crates/tenferro-gpu" }
tenferro-runtime = { path = "../../extern/tenferro-rs/crates/tenferro-runtime" }
tenferro-tensor = { path = "../../extern/tenferro-rs/crates/tenferro-tensor" }
'''
    if old_patch not in s:
        raise SystemExit("MWE [patch.crates-io] block missing")
    s = s.replace(old_patch, "", 1)
    mwe.write_text(s)

print(f"patched {arm} ({side})")

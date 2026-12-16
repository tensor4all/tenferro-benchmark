#!/usr/bin/env python3
"""Layout-class pairing policy for axis-specific benchmark cases (#626).

Axis-specific operations (reductions, softmax/log_softmax, layer_norm/rms_norm,
take_along_axis, 2D concatenate, 2D gather, 2D->3D stack, 3D single-axis FFT,
strided-read reductions, and generalized dot_general contractions) behave
differently depending on whether the operated axis is unit-stride (contiguous)
or strided in each backend's native memory layout:

- Column-major backends (``tenferro-*``, ``julia-base``, ``strided-jl``):
  axis ``0`` is stride-1 (contiguous); axis ``rank - 1`` is outermost strided.
- Row-major backends (``pytorch-*``, ``jax-*``):
  axis ``rank - 1`` is stride-1 (contiguous); axis ``0`` is outermost strided.

Pairing by logical axis compares a contiguous operation in one backend against
a strided operation in another. Every axis-specific case therefore declares a
``layout_class`` (``contiguous_axis`` or ``strided_axis``), carries that class
in its case id, ``run.yaml`` metadata, and published page row, and gives every
backend the axis (or operand axis permutation) that produces the same physical
memory access pattern in its native layout.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CONTIGUOUS_AXIS = "contiguous_axis"
STRIDED_AXIS = "strided_axis"
LAYOUT_CLASSES = (CONTIGUOUS_AXIS, STRIDED_AXIS)

COL_MAJOR = "col_major"
ROW_MAJOR = "row_major"

# Backends grouped by native contiguous storage order.
COL_MAJOR_BACKENDS = frozenset({
    "tenferro-rs",
    "tenferro-direct",
    "tenferro-eager",
    "tenferro-trace",
    "tenferro-cuda",
    "tenferro-cuda-direct",
    "tenferro-cuda-eager",
    "tenferro-cuda-trace",
    "julia-base",
    "strided-jl",
})
ROW_MAJOR_BACKENDS = frozenset({
    "pytorch-cpu",
    "pytorch-cuda",
    "jax-cpu",
    "jax-cuda",
    "jax-cuda-jit",
})

# GPU public-API ops that operate along a declared axis on rank >= 2 inputs.
AXIS_REDUCTION_OPS = frozenset({
    "softmax",
    "log_softmax",
    "masked_softmax",
    "masked_log_softmax",
    "layer_norm",
    "rms_norm",
    "take_along_axis",
    "reduce_sum",
    "reduce_prod",
    "reduce_max",
    "reduce_min",
    "reduce_sum_squares",
    "reduce_mean",
})
SLICE_COPY_OPS = frozenset({"concatenate", "gather", "stack"})
DOT_AXES_OPS = frozenset({"dot_general_axes"})

# Suites whose run.yaml carries layout_pairing metadata.
LAYOUT_PAIRED_SUITES = frozenset({
    "cpu/public_api",
    "cpu/public_api_followups",
    "cpu/perf_issues",
    "gpu/nn",
    "gpu/isolated_ops",
    "gpu/structural",
    "gpu/reuse_contraction",
    "gpu/perf_issues",
})

_NOTE_RE = re.compile(r"\blayout_class=(contiguous_axis|strided_axis)\b")


def native_layout(backend: str) -> str:
    """Return ``col_major`` or ``row_major`` for a known backend name."""
    if backend in COL_MAJOR_BACKENDS:
        return COL_MAJOR
    if backend in ROW_MAJOR_BACKENDS:
        return ROW_MAJOR
    raise ValueError(f"unknown backend layout for {backend!r}")


def infer_from_case_id(case_id: str) -> str | None:
    """Extract ``contiguous_axis`` or ``strided_axis`` from a case id, if present."""
    for cls in LAYOUT_CLASSES:
        if f"_{cls}_" in case_id or case_id.endswith(f"_{cls}") or case_id.startswith(f"{cls}_"):
            return cls
    return None


def extract_from_notes(notes: str | None) -> str | None:
    """Extract ``layout_class=...`` from CSV notes, if present."""
    if not notes:
        return None
    match = _NOTE_RE.search(notes)
    return match.group(1) if match else None


def row_layout_class(row: dict[str, Any]) -> str | None:
    """Return a row's declared layout class from explicit field, notes, or case id."""
    explicit = row.get("layout_class")
    if explicit in LAYOUT_CLASSES:
        return str(explicit)
    from_notes = extract_from_notes(row.get("notes"))
    if from_notes:
        return from_notes
    case_id = str(row.get("case") or row.get("case_id") or row.get("benchmark") or row.get("problem_id") or "")
    return infer_from_case_id(case_id)


def is_strided_read_case(case_id: str, *, group: str | None = None) -> bool:
    """True when a case or group reads from a transposed strided view."""
    return "_strided_read" in str(case_id) or "_strided_read" in str(group or "")


def is_jax_materialized_strided_read(
    case_id: str,
    backend: str,
    suite_id: str | None = None,
    *,
    group: str | None = None,
) -> bool:
    """True when a JAX row on a ``*_strided_read`` case compares a materialized buffer.

    JAX cannot represent a non-contiguous transposed view: ``prepare_jax_inputs``
    passes ``value.T`` (materializing a contiguous row-major buffer before the
    clock), so charting a JAX ratio against tenferro/PyTorch strided-view reads
    pairs a contiguous buffer with a strided view (tenferro-benchmark#628).
    """
    if not str(backend).startswith("jax"):
        return False
    return is_strided_read_case(case_id, group=group)


def backends_layout_compatible(
    arm_row: dict[str, Any],
    ref_row: dict[str, Any],
    suite_id: str | None = None,
) -> bool:
    """True when two rows may be paired in a charted ratio without mixing layouts (#626, #628).

    Rejects:
    - pairing a ``contiguous_axis`` row with a ``strided_axis`` row;
    - pairing any row against a JAX materialized ``*_strided_read`` row.
    """
    arm_cls = row_layout_class(arm_row)
    ref_cls = row_layout_class(ref_row)
    if arm_cls and ref_cls and arm_cls != ref_cls:
        return False
    for row in (arm_row, ref_row):
        case_id = str(row.get("case") or row.get("case_id") or row.get("benchmark") or row.get("problem_id") or "")
        backend = str(row.get("backend") or "")
        group = str(row.get("group") or "")
        if is_jax_materialized_strided_read(case_id, backend, suite_id=suite_id, group=group):
            return False
    return True


def strides_for(shape: list[int] | tuple[int, ...], layout: str) -> tuple[int, ...]:
    """Element strides for a contiguous tensor of ``shape`` in ``layout``."""
    rank = len(shape)
    if layout == COL_MAJOR:
        strides: list[int] = []
        acc = 1
        for dim in shape:
            strides.append(acc)
            acc *= int(dim)
        return tuple(strides)
    if layout == ROW_MAJOR:
        strides = [0] * rank
        acc = 1
        for idx in range(rank - 1, -1, -1):
            strides[idx] = acc
            acc *= int(shape[idx])
        return tuple(strides)
    raise ValueError(f"unknown layout {layout!r}")


def expected_axis(op: str, layout_class: str, layout: str, rank: int, *, transposed_view: bool = False) -> int:
    """The axis index in ``layout`` that produces ``layout_class`` for ``op`` on ``rank`` dims.

    For reduction-like ops (and FFT), ``contiguous_axis`` selects the unit-stride
    axis and ``strided_axis`` selects the outermost strided axis.
    For slice-copying ops (``concatenate``, ``gather``, ``stack``),
    ``contiguous_axis`` selects the outermost axis (whole contiguous slice/buffer
    copies) and ``strided_axis`` selects the innermost axis (strided/interleaved
    access).
    When ``transposed_view`` is True (2D ``*_strided_read`` views), the view's
    physical storage order is the transpose of the backend's native order.
    """
    if layout_class not in LAYOUT_CLASSES:
        raise ValueError(f"invalid layout_class {layout_class!r}")
    if layout not in (COL_MAJOR, ROW_MAJOR):
        raise ValueError(f"invalid layout {layout!r}")
    effective_layout = (ROW_MAJOR if layout == COL_MAJOR else COL_MAJOR) if transposed_view else layout

    if op == "stack":
        # Stacking rank-2 inputs inserts an axis into rank-3 output (0..rank).
        out_outer = rank if effective_layout == COL_MAJOR else 0
        out_inner = 0 if effective_layout == COL_MAJOR else rank
        return out_outer if layout_class == CONTIGUOUS_AXIS else out_inner

    if op in ("concatenate", "gather"):
        # Outermost axis copies whole contiguous blocks/slices.
        outer = rank - 1 if effective_layout == COL_MAJOR else 0
        inner = 0 if effective_layout == COL_MAJOR else rank - 1
        return outer if layout_class == CONTIGUOUS_AXIS else inner

    # Reductions, softmax, norms, take_along_axis, FFT: unit-stride axis is contiguous.
    unit_axis = 0 if effective_layout == COL_MAJOR else rank - 1
    strided_axis = rank - 1 if effective_layout == COL_MAJOR else 0
    return unit_axis if layout_class == CONTIGUOUS_AXIS else strided_axis


def is_gpu_axis_specific(case: dict[str, Any]) -> bool:
    """True if a GPU public-API instance entry is an axis-specific workload."""
    op = str(case.get("op") or "")
    read_op = str(case.get("read_op") or "")
    if read_op in AXIS_REDUCTION_OPS:
        return not bool(case.get("full_reduction"))
    if op in AXIS_REDUCTION_OPS:
        if case.get("full_reduction"):
            return False
        shape = case.get("shape") or []
        return len(shape) >= 2
    if op in SLICE_COPY_OPS:
        shape = case.get("shape") or []
        return len(shape) >= 2
    if op in DOT_AXES_OPS:
        return case.get("variant") in ("batch", "multiple")
    return False


def _batch_dot_has_unit_stride_matrix_axes(
    shape: list[int],
    contracting: list[int],
    batch: list[int],
    layout: str,
) -> bool:
    """True when one of the two non-batch matrix axes of a 3D operand has stride 1."""
    strides = strides_for(shape, layout)
    matrix_axes = [axis for axis in range(len(shape)) if axis not in batch]
    return any(strides[axis] == 1 for axis in matrix_axes)


def _multiple_dot_contracting_adjacent(contracting: list[int]) -> bool:
    """True when the contracted axes occupy a contiguous block of dimensions."""
    if len(contracting) <= 1:
        return True
    ordered = sorted(contracting)
    return ordered == list(range(ordered[0], ordered[0] + len(ordered)))


def check_gpu_case(case: dict[str, Any]) -> list[str]:
    """Validate one GPU public-API case's layout_class and axis mapping."""
    errors: list[str] = []
    case_id = str(case.get("id") or "<unknown>")
    if not is_gpu_axis_specific(case):
        return errors

    cls = case.get("layout_class")
    if cls not in LAYOUT_CLASSES:
        return [f"case {case_id!r} is axis-specific ({case.get('op')}) but lacks valid layout_class (expected one of {LAYOUT_CLASSES})"]

    if infer_from_case_id(case_id) != cls:
        errors.append(f"case {case_id!r} declares layout_class={cls!r} which is missing from its case id")

    op = str(case.get("op") or "")
    read_op = str(case.get("read_op") or "")
    shape = list(case.get("shape") or [])
    rank = len(shape)

    if op in DOT_AXES_OPS:
        variant = case.get("variant")
        by_layout = case.get("dot_by_layout")
        if not isinstance(by_layout, dict) or COL_MAJOR not in by_layout or ROW_MAJOR not in by_layout:
            return errors + [f"case {case_id!r} lacks dot_by_layout entries for {COL_MAJOR} and {ROW_MAJOR}"]
        for layout in (COL_MAJOR, ROW_MAJOR):
            spec = by_layout[layout]
            lhs_shape = list(spec.get("lhs_shape") or [])
            rhs_shape = list(spec.get("rhs_shape") or [])
            lhs_c = list(spec.get("lhs_contracting_dims") or [])
            rhs_c = list(spec.get("rhs_contracting_dims") or [])
            lhs_b = list(spec.get("lhs_batch_dims") or [])
            rhs_b = list(spec.get("rhs_batch_dims") or [])
            if variant == "batch":
                lhs_ok = _batch_dot_has_unit_stride_matrix_axes(lhs_shape, lhs_c, lhs_b, layout)
                rhs_ok = _batch_dot_has_unit_stride_matrix_axes(rhs_shape, rhs_c, rhs_b, layout)
                if cls == CONTIGUOUS_AXIS and not (lhs_ok and rhs_ok):
                    errors.append(
                        f"case {case_id!r} ({layout}, {cls}): batch operands must both have a unit-stride matrix axis"
                    )
                if cls == STRIDED_AXIS and (lhs_ok and rhs_ok):
                    errors.append(
                        f"case {case_id!r} ({layout}, {cls}): strided_axis batch case must have a non-unit-stride operand"
                    )
            elif variant == "multiple":
                lhs_adj = _multiple_dot_contracting_adjacent(lhs_c)
                rhs_adj = _multiple_dot_contracting_adjacent(rhs_c)
                if cls == CONTIGUOUS_AXIS and not (lhs_adj and rhs_adj):
                    errors.append(
                        f"case {case_id!r} ({layout}, {cls}): contiguous_axis multiple-dot operands must have adjacent contracting dims"
                    )
                if cls == STRIDED_AXIS and (lhs_adj and rhs_adj):
                    errors.append(
                        f"case {case_id!r} ({layout}, {cls}): strided_axis multiple-dot must have non-adjacent contracting dims"
                    )
        return errors

    axis_map = case.get("axis_by_layout")
    if not isinstance(axis_map, dict) or COL_MAJOR not in axis_map or ROW_MAJOR not in axis_map:
        return errors + [f"case {case_id!r} lacks axis_by_layout for {COL_MAJOR} and {ROW_MAJOR}"]

    target_op = read_op or op
    transposed_view = bool(read_op)
    for layout in (COL_MAJOR, ROW_MAJOR):
        got_axis = axis_map[layout]
        want_axis = expected_axis(target_op, cls, layout, rank, transposed_view=transposed_view)
        if got_axis != want_axis:
            errors.append(
                f"case {case_id!r}: axis_by_layout[{layout!r}]={got_axis!r} contradicts "
                f"layout_class={cls!r} for {target_op} (expected {want_axis})"
            )
    if transposed_view and "jax" in axis_map:
        want_jax = expected_axis(target_op, cls, ROW_MAJOR, rank, transposed_view=False)
        if axis_map["jax"] != want_jax:
            errors.append(
                f"case {case_id!r}: axis_by_layout['jax']={axis_map['jax']!r} contradicts "
                f"layout_class={cls!r} for native row-major JAX (expected {want_jax})"
            )
    return errors


def check_perf_issue_case(case: dict[str, Any]) -> list[str]:
    """Validate one cpu/perf_issues case's layout_class and axis mapping when axis-specific."""
    kind = str(case.get("kind") or "")
    case_id = str(case.get("id") or "<unknown>")
    if kind != "fft_axis_c2c":
        return []

    errors: list[str] = []
    cls = case.get("layout_class")
    if cls not in LAYOUT_CLASSES:
        return [f"case {case_id!r} (fft_axis_c2c) lacks valid layout_class (expected one of {LAYOUT_CLASSES})"]
    if infer_from_case_id(case_id) != cls:
        errors.append(f"case {case_id!r} declares layout_class={cls!r} which is missing from its case id")

    params = case.get("params") or {}
    if params.get("layout_class") != cls:
        errors.append(f"case {case_id!r}: params.layout_class={params.get('layout_class')!r} != {cls!r}")
    backend = str(case.get("backend") or "")
    layout = native_layout(backend)
    want_axis = expected_axis("fft_axis_c2c", cls, layout, 3)
    got_axis = params.get("axis")
    if got_axis != want_axis:
        errors.append(
            f"case {case_id!r} ({backend}, {layout}): params.axis={got_axis!r} contradicts "
            f"layout_class={cls!r} (expected {want_axis})"
        )
    return errors


def check_gpu_perf_issue_case(case: dict[str, Any]) -> list[str]:
    """Validate one gpu/perf_issues case's layout_class and native gather axis."""
    kind = str(case.get("kind") or "")
    case_id = str(case.get("id") or "<unknown>")
    if kind != "gather_single_axis":
        return []

    errors: list[str] = []
    cls = case.get("layout_class")
    if cls not in LAYOUT_CLASSES:
        return [f"case {case_id!r} (gather_single_axis) lacks valid layout_class (expected one of {LAYOUT_CLASSES})"]
    if infer_from_case_id(case_id) != cls:
        errors.append(f"case {case_id!r} declares layout_class={cls!r} which is missing from its case id")

    params = case.get("params") or {}
    if params.get("layout_class") != cls:
        errors.append(f"case {case_id!r}: params.layout_class={params.get('layout_class')!r} != {cls!r}")
    shape = params.get("shape") or []
    backend = str(case.get("backend") or "")
    layout = native_layout(backend)
    want_axis = expected_axis("gather", cls, layout, len(shape))
    got_axis = params.get("axis")
    if got_axis != want_axis:
        errors.append(
            f"case {case_id!r} ({backend}, {layout}): params.axis={got_axis!r} contradicts "
            f"layout_class={cls!r} (expected {want_axis})"
        )
    return errors


def _strip_layout_class(case_id: str) -> str:
    for cls in LAYOUT_CLASSES:
        if f"_{cls}_" in case_id:
            return case_id.replace(f"_{cls}_", "_")
        if case_id.endswith(f"_{cls}"):
            return case_id[: -len(f"_{cls}")]
    return case_id


def check_paired_classes(cases: list[dict[str, Any]], *, predicate) -> list[str]:
    """Ensure every axis-specific workload declares BOTH contiguous_axis and strided_axis rows."""
    by_stem: dict[str, set[str]] = {}
    for case in cases:
        if not predicate(case):
            continue
        cls = case.get("layout_class")
        if cls not in LAYOUT_CLASSES:
            continue
        stem = _strip_layout_class(str(case.get("id") or ""))
        by_stem.setdefault(stem, set()).add(cls)
    errors: list[str] = []
    for stem, classes in sorted(by_stem.items()):
        missing = [cls for cls in LAYOUT_CLASSES if cls not in classes]
        if missing:
            errors.append(f"axis-specific workload {stem!r} is missing layout_class(es): {', '.join(missing)}")
    return errors


def check_suite(suite: dict[str, Any], root: Path) -> list[str]:
    """Validate layout_class declarations for a benchmark suite YAML and its instances."""
    suite_id = str(suite.get("suite_id") or "")
    if suite_id not in ("gpu/nn", "gpu/isolated_ops", "gpu/structural", "gpu/reuse_contraction",
                        "gpu/perf_issues", "cpu/perf_issues"):
        return []
    problems = suite.get("problems")
    if not isinstance(problems, dict):
        return []
    source = problems.get("source")
    if not source or source == "generated":
        return []
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = Path(root) / source_path
    if not source_path.is_file() or source_path.suffix != ".json":
        return []
    try:
        document = json.loads(source_path.read_text(encoding="utf-8"))
    except ValueError:
        return []
    if isinstance(document, list):
        entries = document
    elif isinstance(document, dict):
        entries = document.get("cases") or []
    else:
        return []
    if not isinstance(entries, list):
        return []

    include = set(problems.get("include") or [])
    exclude = set(problems.get("exclude") or [])
    selected = [entry for entry in entries if isinstance(entry, dict) and (not include or entry.get("id") in include) and entry.get("id") not in exclude]

    errors: list[str] = []
    if suite_id in ("gpu/nn", "gpu/isolated_ops", "gpu/structural", "gpu/reuse_contraction"):
        for case in selected:
            errors.extend(check_gpu_case(case))
        errors.extend(check_paired_classes(selected, predicate=is_gpu_axis_specific))
    elif suite_id == "cpu/perf_issues":
        for case in selected:
            errors.extend(check_perf_issue_case(case))
        errors.extend(check_paired_classes(selected, predicate=lambda c: c.get("kind") == "fft_axis_c2c"))
    elif suite_id == "gpu/perf_issues":
        for case in selected:
            errors.extend(check_gpu_perf_issue_case(case))
        errors.extend(check_paired_classes(
            selected, predicate=lambda c: c.get("kind") == "gather_single_axis"))
    return errors


def build_run_layout_pairing(
    suite_id: str,
    *,
    case_classes: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build the ``layout_pairing`` metadata block for ``run.yaml``."""
    if case_classes:
        classes = sorted(set(case_classes.values()))
    elif suite_id in LAYOUT_PAIRED_SUITES:
        classes = list(LAYOUT_CLASSES)
    else:
        return None
    block: dict[str, Any] = {
        "policy": "memory_access_pattern",
        "classes": classes,
        "native_layouts": {
            COL_MAJOR: ["tenferro-rs", "julia"],
            ROW_MAJOR: ["pytorch", "jax"],
        },
    }
    if case_classes:
        block["case_classes"] = dict(sorted(case_classes.items()))
    return block

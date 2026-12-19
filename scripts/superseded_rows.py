#!/usr/bin/env python3
"""Registry of legacy published rows superseded by tenferro-benchmark#626.

Old rows are retained in published pages and summaries with their recorded
timings intact, marked ``superseded`` so no cross-layout ratio is computed
from them while preserving full historical traceability.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from layout_class import row_layout_class
from result_status import SUPERSEDED_STATUS

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "benchmarks" / "superseded-rows.yaml"
SUPERSEDED_MARK = "superseded"


@lru_cache(maxsize=None)
def _load(path: Path = REGISTRY) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def entry(
    suite_id: str,
    case: str,
    *,
    sub_suite: str | None = None,
    layout_class: str | None = None,
    path: Path = REGISTRY,
) -> dict[str, Any] | None:
    """Return the supersession metadata for a legacy row, or ``None``."""
    if layout_class:
        return None
    doc = _load(path)
    suites = doc.get("rows") or {}
    suite_entries = suites.get(suite_id)
    if not isinstance(suite_entries, dict):
        return None
    bucket = None
    if sub_suite and sub_suite in suite_entries:
        bucket = suite_entries[sub_suite]
    elif "*" in suite_entries:
        bucket = suite_entries["*"]
    if not isinstance(bucket, dict):
        return None
    spec = bucket.get(case)
    if spec is None:
        return None
    default_ref = str(doc.get("ref") or "tenferro-benchmark#626")
    default_reason = " ".join(str(doc.get("reason") or "").split())
    return {
        "ref": str(spec.get("ref") or default_ref),
        "reason": " ".join(str(spec.get("reason") or default_reason).split()),
        "replaced_by": [str(item) for item in (spec.get("replaced_by") or [])],
    }


def sub_suite_from_group(group: str | None) -> str | None:
    if not group:
        return None
    first = str(group).split(" / ", 1)[0].strip()
    if first.startswith("suite="):
        return first.removeprefix("suite=")
    return None


def apply_to_summary_row(suite_id: str, row: dict[str, Any], *, path: Path = REGISTRY) -> dict[str, Any]:
    """Return a copy of a summary row marked ``superseded`` if it matches the registry."""
    if row.get("status") == SUPERSEDED_STATUS:
        return row
    cls = row_layout_class(row)
    spec = entry(
        suite_id,
        str(row.get("case") or ""),
        sub_suite=sub_suite_from_group(row.get("group")),
        layout_class=cls,
        path=path,
    )
    if spec is None:
        return row
    updated = dict(row)
    # Keep recorded median/iqr intact so historical measurements are preserved.
    if updated.get("status") in ("ok", None, ""):
        updated["status"] = SUPERSEDED_STATUS
    updated["superseded_ref"] = spec["ref"]
    if spec["replaced_by"]:
        updated["replaced_by"] = list(spec["replaced_by"])
    if not updated.get("reason"):
        updated["reason"] = f"{spec['ref']}: {spec['reason']}"
    return updated


def apply_to_document(document: dict[str, Any], *, path: Path = REGISTRY) -> dict[str, Any]:
    """Return a summary document with any matching legacy rows marked ``superseded``."""
    suite_id = str(document.get("suite_id") or "")
    rows = document.get("rows")
    if not suite_id or not isinstance(rows, list):
        return document
    updated_rows = [apply_to_summary_row(suite_id, row, path=path) for row in rows]
    if updated_rows == rows:
        return document
    return {**document, "rows": updated_rows}


def _profile_suite_from_paths(paths: list[Path]) -> tuple[str, str] | None:
    """The (profile, suite_id) a list of run CSV paths belongs to, if any."""
    results_root = (ROOT / "data" / "results").resolve()
    identities: set[tuple[str, str]] = set()
    for path in paths:
        try:
            relative = Path(path).resolve().relative_to(results_root)
        except ValueError:
            continue
        parts = relative.parts
        if len(parts) >= 3:
            identities.add((parts[0], f"{parts[1]}/{parts[2]}"))
    if len(identities) == 1:
        return next(iter(identities))
    return None


def retained_rows(
    profile: str,
    suite_id: str,
    *,
    path: Path = REGISTRY,
    root: Path = ROOT,
) -> list[dict[str, str]]:
    """Rows of the retained historical run that the supersession registry covers."""
    doc = _load(path)
    retained = ((doc.get("retained_runs") or {}).get(profile) or {})
    run = retained.get(suite_id)
    if not run:
        return []
    run_dir = Path(root) / "data" / "results" / str(run).strip("/")
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"{path}: retained run {run_dir} for {profile} {suite_id} is missing"
        )
    from cell_corrections import read_rows

    rows: list[dict[str, str]] = []
    for csv_path in sorted(run_dir.glob("*.csv")):
        for row in read_rows(csv_path):
            spec = entry(
                suite_id,
                str(row.get("benchmark") or ""),
                sub_suite=str(row.get("suite") or "") or None,
                layout_class=row_layout_class(row),
                path=path,
            )
            if spec is not None:
                rows.append(row)
    if not rows:
        raise ValueError(
            f"{path}: retained run {run_dir} for {profile} {suite_id} has no "
            "superseded rows to carry"
        )
    return rows


def retained_rows_for_paths(
    paths: list[Path], *, suite_id: str | None = None, path: Path = REGISTRY
) -> list[dict[str, str]]:
    """Retained rows for the profile/suite the CSV paths belong to."""
    identity = _profile_suite_from_paths(paths)
    if identity is None:
        return []
    profile, inferred_suite = identity
    if suite_id is not None and suite_id != inferred_suite:
        return []
    return retained_rows(profile, inferred_suite, path=path)


def page_note(entries: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Markdown section naming superseded rows preserved in the table above."""
    if not entries:
        return []
    seen: dict[str, dict[str, Any]] = {}
    for label, spec in entries:
        seen.setdefault(label, spec)
    lines = [
        "",
        "## Superseded rows",
        "",
        "The following legacy axis-specific rows are preserved with their original recorded "
        "values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). "
        "Do not read ratios across backends from these rows; use the `contiguous_axis` and "
        "`strided_axis` replacement rows instead.",
        "",
    ]
    for label, spec in sorted(seen.items()):
        repl = ", ".join(f"`{name}`" for name in spec.get("replaced_by") or [])
        suffix = f" Replaced by: {repl}." if repl else ""
        lines.append(f"- `{label}` ({spec['ref']}): {spec['reason']}.{suffix}")
    return lines

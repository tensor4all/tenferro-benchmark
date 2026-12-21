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


def retained_run_dir(
    profile: str, suite_id: str, *, path: Path = REGISTRY, root: Path = ROOT
) -> Path | None:
    retained = ((_load(path).get("retained_runs") or {}).get(profile) or {})
    run = retained.get(suite_id)
    return Path(root) / "data" / "results" / str(run).strip("/") if run else None


def retained_rows(
    profile: str,
    suite_id: str,
    *,
    path: Path = REGISTRY,
    root: Path = ROOT,
) -> list[dict[str, str]]:
    """Rows of the retained historical run that the supersession registry covers."""
    run_dir = retained_run_dir(profile, suite_id, path=path, root=root)
    if run_dir is None:
        return []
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



def carry_document_rows(
    previous: dict[str, Any], current: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Carry ``superseded`` rows a new publication no longer collects.

    A weekly GPU collection runs only the current layout-paired cases, so its
    summary does not include the historical pre-#626 rows kept in the published
    page.  Those rows exist only in the previously published summary; carry
    them forward (sorted with the new rows) instead of deleting them.
    """
    legacy = [
        row for row in previous.get("rows", []) if row.get("status") == SUPERSEDED_STATUS
    ]
    if not legacy:
        return current, []
    present = {(row.get("case"), row.get("backend")) for row in current.get("rows", [])}
    carried = [
        row for row in legacy if (row.get("case"), row.get("backend")) not in present
    ]
    if not carried:
        return current, []
    rows = sorted(
        list(current.get("rows", [])) + carried,
        key=lambda row: (
            str(row.get("case", "")),
            str(row.get("group", "")),
            str(row.get("backend", "")),
        ),
    )
    return {**current, "rows": rows}, carried


def _markdown_sections(lines: list[str]) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    body: list[str] = []
    for line in lines:
        if line.startswith("## "):
            sections.append((heading, body))
            heading = line.strip()
            body = [line]
        else:
            body.append(line)
    sections.append((heading, body))
    return sections


def _cell_case(line: str) -> str:
    case = line.strip().strip("|").split("|", 1)[0].strip()
    return case[:-2].strip() if case.endswith(" †") else case


def _row_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _tables(body: list[str]) -> list[tuple[int, int, list[str]]]:
    """(header_index, end_index, header_cells) for each Markdown table with a Case header."""
    tables = []
    i = 0
    while i < len(body):
        if body[i].startswith("| Case |"):
            end = i + 1
            while end < len(body) and body[end].startswith("|"):
                end += 1
            tables.append((i, end, _row_cells(body[i])))
            i = end
        else:
            i += 1
    return tables


def carry_markdown_rows(
    previous_markdown: str,
    current_markdown: str,
    carried: list[dict[str, Any]],
) -> str:
    """Put historical superseded table rows and note back into a new page."""
    if not carried:
        return current_markdown
    legacy_cases = {str(row.get("case") or "") for row in carried}
    replaced_by = {
        str(row.get("case") or ""): [str(name) for name in row.get("replaced_by") or []]
        for row in carried
    }
    previous_lines = previous_markdown.splitlines()
    old_sections = _markdown_sections(previous_lines)
    legacy_by_section: dict[str, list[tuple[str, list[str], str]]] = {}
    superseded_section: list[str] = []
    for heading, body in old_sections:
        if heading == "## Superseded rows" and not superseded_section:
            superseded_section = list(body)
            while superseded_section and not superseded_section[-1].strip():
                superseded_section.pop()
        for header_index, end, header_cells in _tables(body):
            for line in body[header_index + 2:end]:
                if "(superseded)" in line and _cell_case(line) in legacy_cases:
                    legacy_by_section.setdefault(heading, []).append(
                        (_cell_case(line), header_cells, line)
                    )

    lines = current_markdown.splitlines()
    sections = _markdown_sections(lines)
    rebuilt: list[str] = []
    for heading, body in sections:
        entries = legacy_by_section.get(heading, [])
        if entries:
            table_lines = list(body)
            for case, old_header, legacy_line in entries:
                tables = _tables(table_lines)
                if not tables:
                    continue
                targets = [
                    table
                    for table in tables
                    if set(old_header) & set(table[2])
                ]
                if not targets:
                    continue
                header_index, end, new_header = max(
                    targets,
                    key=lambda table: len(set(old_header) & set(table[2])),
                )
                old_cells = _row_cells(legacy_line)
                old_by_name = dict(zip(old_header, old_cells))
                values = []
                for column in new_header:
                    if column in old_by_name:
                        values.append(old_by_name[column])
                    elif column == "Case":
                        values.append(legacy_line.split("|", 2)[1].strip())
                    else:
                        values.append("—")
                new_line = "| " + " | ".join(values) + " |"
                replacements = replaced_by.get(case, [])
                target = next(
                    (
                        i
                        for i in range(header_index + 2, end)
                        if _cell_case(table_lines[i]) in replacements
                    ),
                    end,
                )
                table_lines.insert(target, new_line)
            body = table_lines
        rebuilt.extend(body)

    historical = len(carried)
    for i, line in enumerate(rebuilt):
        if not line.startswith("Measured cells:") or "Historical cells:" in line:
            continue
        note = (
            f"Historical cells: **{historical}** (status `superseded`, excluded from "
            "the current counts above and listed under Superseded rows). "
        )
        if "Unsupported cells do not count as measured coverage." in line:
            rebuilt[i] = line.replace(
                "Unsupported cells do not count as measured coverage.",
                note + "Unsupported and historical cells do not count as measured coverage.",
            )
        else:
            rebuilt[i] = line.rstrip() + " " + note.rstrip()
        break

    if superseded_section and not any(
        line.strip() == "## Superseded rows" for line in rebuilt
    ):
        anchor = next(
            (i for i, line in enumerate(rebuilt) if line.strip() == "## Run metadata"),
            len(rebuilt),
        )
        rebuilt[anchor:anchor] = superseded_section + [""]
    return "\n".join(rebuilt) + "\n"

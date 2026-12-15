#!/usr/bin/env python3
"""Validate benchmark suite YAML files, run YAML files, and result JSONL records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError

import layout_class
import regime_policy

PROJECT_DIR = Path(__file__).resolve().parents[1]
SUITE_SCHEMA = PROJECT_DIR / "schemas" / "benchmark-suite.schema.json"
RUN_SCHEMA = PROJECT_DIR / "schemas" / "benchmark-run.schema.json"
RESULT_SCHEMA = PROJECT_DIR / "schemas" / "benchmark-result.schema.json"
PERMUTATION_RESULT_SCHEMA = PROJECT_DIR / "schemas" / "permutation-result.schema.json"


class ValidationLoadError(Exception):
    """Raised when an input or schema file cannot be loaded."""


def load_json(path: Path) -> Any:
    try:
        with path.open() as fh:
            return json.load(fh)
    except OSError as exc:
        raise ValidationLoadError(f"{path}: failed to read JSON: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValidationLoadError(f"{path}: invalid JSON: {exc}") from exc


def load_yaml(path: Path) -> Any:
    try:
        with path.open() as fh:
            return yaml.safe_load(fh)
    except OSError as exc:
        raise ValidationLoadError(f"{path}: failed to read YAML: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValidationLoadError(f"{path}: invalid YAML: {exc}") from exc
    except RecursionError as exc:
        raise ValidationLoadError(f"{path}: invalid YAML: {exc}") from exc
    except ValueError as exc:
        # `open()`/`read()` raise `UnicodeDecodeError` (a `ValueError`) for bytes
        # that are not UTF-8; it used to escape this handler and abort the rest.
        raise ValidationLoadError(f"{path}: invalid YAML: {exc}") from exc
    except AttributeError as exc:
        # PyYAML 6.0.3's implicit `!!timestamp` resolver raises `AttributeError`
        # (`None.groupdict()`) for an unparsable value, which is not a `YAMLError`;
        # it used to escape this handler and abort the remaining inputs.
        raise ValidationLoadError(f"{path}: invalid YAML: {exc}") from exc


def validator_for(schema_path: Path) -> Draft202012Validator:
    schema = load_json(schema_path)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValidationLoadError(f"{schema_path}: invalid JSON schema: {exc.message}") from exc
    return Draft202012Validator(schema, format_checker=FormatChecker())


def print_errors(path: Path, errors: list[Any]) -> None:
    for error in errors:
        location = ".".join(str(part) for part in error.absolute_path)
        prefix = f"{path}:{location}" if location else str(path)
        print(f"{prefix}: {error.message}", file=sys.stderr)


def validate_object(path: Path, obj: Any, validator: Draft202012Validator) -> bool:
    errors = sorted(validator.iter_errors(obj), key=lambda err: list(err.absolute_path))
    if errors:
        print_errors(path, errors)
        return False
    return True


def validate_unique_problem_ids(path: Path, suite: Any) -> bool:
    if not isinstance(suite, dict):
        return True
    problems = suite.get("problems")
    if not isinstance(problems, list):
        return True
    if not all(isinstance(problem, dict) for problem in problems):
        return True

    ok = True
    seen: dict[str, int] = {}
    for index, problem in enumerate(problems):
        if not isinstance(problem, dict):
            continue
        problem_id = problem.get("id")
        if not isinstance(problem_id, str):
            continue
        if problem_id in seen:
            first_index = seen[problem_id]
            print(
                f"{path}:problems.{index}.id: duplicate problem id {problem_id!r} "
                f"(first seen at problems.{first_index}.id)",
                file=sys.stderr,
            )
            ok = False
        else:
            seen[problem_id] = index
    return ok


def validate_suite(path: Path) -> bool:
    try:
        validator = validator_for(SUITE_SCHEMA)
        suite = load_yaml(path)
    except ValidationLoadError as exc:
        print(exc, file=sys.stderr)
        return False
    ok = validate_object(path, suite, validator) and validate_unique_problem_ids(path, suite)
    # The regime rule is a load-time check, not a publishing-time one: a GPU case
    # with no declared regime, or a throughput case below its family floor, is a
    # suite error here as well as in the dashboard.  It only reads a document the
    # schema accepted: a malformed `defaults` (a list, say) is a schema error, not
    # an exception thrown out of the checker.
    if ok:
        skips: list[str] = []
        for message in regime_policy.check_suite(suite, PROJECT_DIR, skips=skips):
            print(f"{path}: {message}", file=sys.stderr)
            ok = False
        for message in layout_class.check_suite(suite, PROJECT_DIR):
            print(f"{path}: {message}", file=sys.stderr)
            ok = False
        # A `missing_source: skip` that only lives in the config is the same
        # silent hole as an unreadable catalogue: name it on every run.
        for line in skips:
            print(f"{path}: {line}", file=sys.stderr)
    return ok


def validate_run(path: Path) -> bool:
    try:
        validator = validator_for(RUN_SCHEMA)
        run = load_yaml(path)
    except ValidationLoadError as exc:
        print(exc, file=sys.stderr)
        return False
    return validate_object(path, run, validator)


def validate_results(path: Path, schema_path: Path = RESULT_SCHEMA) -> bool:
    try:
        validator = validator_for(schema_path)
    except ValidationLoadError as exc:
        print(exc, file=sys.stderr)
        return False
    ok = True
    records = 0
    try:
        fh = path.open()
    except OSError as exc:
        print(f"{path}: failed to read JSONL: {exc}", file=sys.stderr)
        return False
    with fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                print(f"{path}:{line_no}: invalid JSON: {exc}", file=sys.stderr)
                ok = False
                continue
            records += 1
            record_path = Path(f"{path}:{line_no}")
            if not validate_object(record_path, record, validator):
                ok = False
    if records == 0:
        print(f"{path}: no JSON records found", file=sys.stderr)
        ok = False
    return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument(
        "--kind",
        choices=["suite", "run", "result", "permutation-result"],
        default="suite",
        help=(
            "Validate suite YAML, run YAML, benchmark-result.schema.json JSONL "
            "records, or cpu/permutation's permutation-result.schema.json JSONL "
            "records."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ok = True
    for path in args.paths:
        if args.kind == "suite":
            ok = validate_suite(path) and ok
        elif args.kind == "run":
            ok = validate_run(path) and ok
        elif args.kind == "permutation-result":
            ok = validate_results(path, PERMUTATION_RESULT_SCHEMA) and ok
        else:
            ok = validate_results(path) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

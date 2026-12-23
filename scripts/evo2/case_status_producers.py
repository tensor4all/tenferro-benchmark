#!/usr/bin/env python3
"""Print the run suites whose runner writes case_status.json, one per line.

run.sbatch's validator and its tests both read this, so neither lists the
producers by hand. Entry points are the runners run.sbatch starts; from each one
the walk follows the scripts a shell source names and, for Python, its imports
(AST) and script-name strings. Every file reached must either visibly write the
file or be listed below. Anything else is an error: a new module cannot become a
producer unnoticed by building the file name in a way the pattern misses. An
import or -m target that is no repository file, stdlib module or listed package
is an error too, so a module found through another sys.path entry is not skipped.

Standard library only: the worker runs this with the host's python3.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

# Any mention counts, not only known write spellings (open(), a path variable, a
# redirection).
USE = re.compile(r"\bwrite_case_status\b|case_status[\w{}$]*\.json")

# These name the file without originating a status: the writer's definition, the
# merge of per-thread files a producer already wrote, and readers of finished runs.
PLUMBING = {
    "scripts/case_status.py",
    "scripts/finalize_run.py",
    "scripts/route_coverage.py",
}

# Rendering and ingestion edges the walk does not take: these steps only read
# finished runs, and behind them sit the GPU writers no CPU collection runs.
# Only the named targets are cut; anything else these files refer to is followed.
NOT_FOLLOWED = {
    "scripts/publish_run.sh": {
        "scripts/regenerate_report_summaries.py",
        "scripts/render_run.py",
    },
    "scripts/ci/result_ingestion.py": {
        "scripts/ci/check_gpu_run.py",
        "scripts/ci/cpu_ingestion_adapter.py",
        "scripts/ci/gpu_ingestion_adapter.py",
    },
}

# Reached from a runner and known not to write case_status.json. Add a file here
# only after reading it; a producer needs no entry.
NON_PRODUCERS = {
    "mwe/cpu_followup/mkl_fft.py",
    "mwe/cpu_followup/reference.jl",
    "mwe/cpu_followup/reference.py",
    "mwe/cpu_followup/validation.py",
    "scripts/bench_selection.py",
    "scripts/benchmark_cpu_fft_python.py",
    "scripts/benchmark_cpu_ops_python.py",
    "scripts/benchmark_cpu_public_api_jax.py",
    "scripts/benchmark_cpu_public_api_julia.jl",
    "scripts/benchmark_cpu_public_api_python.py",
    "scripts/benchmark_einsum_omeinsum.jl",
    "scripts/benchmark_host_idle.sh",
    "scripts/benchmark_layout.py",
    "scripts/benchmark_libtorch_reference.py",
    "scripts/benchmark_metadata_clone.jl",
    "scripts/benchmark_overhead_smoke.py",
    "scripts/benchmark_permutation.jl",
    "scripts/benchmark_python.py",
    "scripts/benchmark_wall.py",
    "scripts/cell_corrections.py",
    "scripts/ci/__init__.py",
    "scripts/ci/result_ingestion.py",
    "scripts/collect_cpu_info.py",
    "scripts/collect_gpu_info.py",
    "scripts/collect_run_metadata.py",
    "scripts/cpu_followup_cases.py",
    "scripts/cpu_gap_mwe_python.py",
    "scripts/cpu_pinning.sh",
    "scripts/cpu_umbrella_references.py",
    "scripts/format_cpu_fft_results.py",
    "scripts/format_cpu_ops_results.py",
    "scripts/format_elementwise_results.py",
    "scripts/format_public_api_candidate_report.py",
    "scripts/generate_cpu_latency_cases.py",
    "scripts/generate_overhead_smoke_cases.py",
    "scripts/generate_perf_issue_cases.py",
    "scripts/generate_session_matrix_cases.py",
    "scripts/gpu_perf_issue_references.py",
    "scripts/host_os.sh",
    "scripts/layout_class.py",
    "scripts/observer_follow_host.sh",
    "scripts/perf_issues_needs_followup_mwe.py",
    "scripts/public_api_candidates.py",
    "scripts/public_api_followups.py",
    "scripts/public_api_selection.sh",
    "scripts/publish_run.sh",
    "scripts/python_venv.sh",
    "scripts/regime_policy.py",
    "scripts/report_summary.py",
    "scripts/result_status.py",
    "scripts/run_all.sh",
    "scripts/run_all_python.sh",
    "scripts/run_all_rust.sh",
    "scripts/run_cpu_fft.sh",
    "scripts/run_cpu_followup.sh",
    "scripts/run_cpu_latency.sh",
    "scripts/run_cpu_ops.sh",
    "scripts/run_cpu_public_api.sh",
    "scripts/run_cpu_session.sh",
    "scripts/run_elementwise.sh",
    "scripts/run_overhead_smoke.sh",
    "scripts/run_perf_issues.sh",
    "scripts/run_permutation.sh",
    "scripts/run_publication_gate.sh",
    "scripts/run_small_work.sh",
    "scripts/setup_extern_deps.sh",
    "scripts/suite_instances.py",
    "scripts/superseded_rows.py",
    "scripts/sync_pinning_rows.py",
    "scripts/tenferro_checkout.sh",
    "scripts/thread_env.sh",
    "scripts/validate_benchmark_suite.py",
}

# Imported modules that are installed packages, not repository code.
EXTERNAL_MODULES = {
    "campaign_toolkit", "jax", "jsonschema", "numpy", "opt_einsum", "scipy", "torch", "yaml",
}
# Directories a source adds to sys.path before importing from them.
EXTRA_IMPORT_DIRS = ("mwe/cpu_followup",)

SCRIPT_PATH = re.compile(r"[\w./-]*/[\w-]+")
SCRIPT_NAME = re.compile(r"[\w./-]*\w\.(?:sh|py|jl)\b")
SHELL_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\b|import\s+([\w., ]+))", re.M)
SHELL_MODULE = re.compile(r"(?<!\S)-m[ \t]+[\"']?([A-Za-z_][\w.]*)")


class ScanError(Exception):
    pass


def code_of(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def cell_runners(root: Path, worker: Path) -> dict[str, str]:
    """Suite -> runner script, by executing run_cell() against stub runners."""
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}

    def bash(args: list[str], cwd: str) -> str:
        result = subprocess.run(["bash", *args], cwd=cwd, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise ScanError(f"{worker}: {result.stderr.strip()}")
        return result.stdout

    with tempfile.TemporaryDirectory() as tmp:
        stubs = Path(tmp) / "scripts"
        stubs.mkdir()
        for real in (root / "scripts").glob("run_*.sh"):
            stub = stubs / real.name
            stub.write_text(f"#!/usr/bin/env bash\necho {real.name}\n", encoding="utf-8")
            stub.chmod(0o755)
        script = (
            "set -euo pipefail\n"
            f'EVO2_SBATCH_SOURCE_ONLY=1 source "{worker}"\n'
            "latency_run=unused\n"
            'run_cell cell "$1" unused 1\n'
        )
        runners = {}
        for line in bash([str(worker), "--list-cells"], tmp).splitlines():
            _cell, group, _threads, suites, _budget = line.split("\t")
            runner = bash(["-c", script, "runner", group], tmp).strip()
            for suite in suites.split(","):
                runners[suite] = runner
    return runners


def suite_runners(root: Path, worker: Path) -> dict[str, str]:
    """cell_runners() plus the suites only a mode argument reaches."""
    runners = cell_runners(root, worker)
    named = set(re.findall(r"\./scripts/(run_\w+\.sh)", code_of(worker)))
    for name in sorted(named - set(runners.values())):
        path = root / "scripts" / name
        if not path.is_file():
            continue
        declared = re.search(r'^SUITE_ID="(cpu/\w+)"', code_of(path), re.M)
        if declared:
            runners[declared.group(1)] = name
        elif name != "run_cpu_followup.sh":
            raise ScanError(f"{name}: cannot tell which suite it records")
    return runners


def resolve(root: Path, origin: Path, name: str) -> Path | None:
    """The repository file a script name or module path refers to, if any."""
    parts = [part for part in name.split("/") if part not in ("", ".", "..")]
    # A shell reference carries its directory variable ("SCRIPT_DIR/x.sh"), so
    # leading components are dropped until the rest names a file.
    for start in range(len(parts)):
        tail = Path(*parts[start:])
        for base in (root / "scripts", root, origin.parent):
            if (base / tail).is_file():
                return base / tail
    return None


def module_files(root: Path, origin: Path, module: str) -> list[Path]:
    """The repository files that importing or running a module executes."""
    name = module.lstrip(".")
    level = len(module) - len(name)
    parts = name.split(".") if name else []
    if level:
        bases = [origin.parents[level - 1]]
    else:
        bases = [root / "scripts", root, origin.parent, *(root / name for name in EXTRA_IMPORT_DIRS)]
        top = parts[0]
        local = any((base / top).is_dir() or (base / f"{top}.py").is_file() for base in bases)
        if not local and top not in sys.stdlib_module_names and top not in EXTERNAL_MODULES:
            raise ScanError(
                f"{origin.relative_to(root).as_posix()}: imports {top}, which is no repository "
                "file, stdlib module or EXTERNAL_MODULES entry"
            )
    files = []
    for base in bases:
        # Every parent package runs its __init__.py; -m on a package runs __main__.py.
        candidates = [base.joinpath(*parts[:end], "__init__.py") for end in range(len(parts) + 1)]
        if parts:
            candidates.append(base.joinpath(*parts).with_suffix(".py"))
            candidates.append(base.joinpath(*parts, "__main__.py"))
        files += [path for path in candidates if path.is_file()]
    return files


def python_references(path: Path, source: str) -> tuple[list[str], list[str]]:
    """(script names, module names) a Python source refers to."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ScanError(f"{path}: cannot parse: {error}") from error
    names, modules = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            modules.append(prefix)
            # The imported name may be a submodule or just an attribute.
            joint = "" if prefix.endswith(".") else "."
            modules += [f"{prefix}{joint}{alias.name}" for alias in node.names if alias.name != "*"]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
            "__import__", "import_module", "run_module", "run_path", "spec_from_file_location",
        ):
            constants = [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
            if not constants:
                raise ScanError(f"{path}:{node.lineno}: dynamic import the scan cannot follow")
            for value in constants:
                if isinstance(value, str):
                    (names if SCRIPT_NAME.fullmatch(value) else modules).append(value)
        elif isinstance(node, (ast.List, ast.Tuple)):
            # A command line: [sys.executable, "-m", "module"].
            for flag, value in zip(node.elts, node.elts[1:]):
                if isinstance(flag, ast.Constant) and flag.value == "-m":
                    if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                        raise ScanError(f"{path}:{node.lineno}: -m target the scan cannot follow")
                    modules.append(value.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A string that is only a script path, not prose mentioning one.
            if SCRIPT_NAME.fullmatch(node.value) or SCRIPT_PATH.fullmatch(node.value):
                names.append(node.value)
    return names, modules


def references(root: Path, path: Path) -> list[Path]:
    """The repository files a source runs or imports."""
    if path.suffix == ".py":
        names, modules = python_references(path, path.read_text(encoding="utf-8"))
    else:
        code = code_of(path)
        names = SCRIPT_NAME.findall(code) + SCRIPT_PATH.findall(code)
        modules = []
        if path.suffix != ".jl":
            # Inline `python -c` / heredoc programs import modules too.
            for source, plain in SHELL_IMPORT.findall(code):
                for module in (source or plain).split(","):
                    if module.strip():
                        modules.append(module.split()[0])
            modules += SHELL_MODULE.findall(code)
    targets = []
    for name in names:
        target = resolve(root, path, name)
        # A name without a suffix counts only if it is a script with a shebang.
        if target and (target.suffix or target.read_bytes()[:2] == b"#!"):
            targets.append(target)
    for module in modules:
        if module.strip("."):
            targets += module_files(root, path, module)
    return targets


def writes_case_status(root: Path, runner: str, other_runners: set[str]) -> tuple[bool, set[str]]:
    """(whether the runner's sources write the file, reached files nobody classified).

    Other suites' runners are not followed: run_all.sh can start them, but the
    worker switches those follow-ups off and runs each one on its own.
    """
    skipped = {root / "scripts" / name for name in other_runners - {runner}}
    pending, seen = [root / "scripts" / runner], set()
    writes, unknown = False, set()
    while pending:
        path = pending.pop()
        if path in seen or path in skipped or not path.is_file():
            continue
        seen.add(path)
        name = path.relative_to(root).as_posix()
        if name not in PLUMBING:
            if USE.search(code_of(path)):
                if name in NON_PRODUCERS:
                    raise ScanError(f"{name}: listed as a non-producer but names case_status.json")
                writes = True
            elif name not in NON_PRODUCERS:
                unknown.add(name)
        for target in references(root, path):
            if target.relative_to(root).as_posix() not in NOT_FOLLOWED.get(name, ()):
                pending.append(target)
    return writes, unknown


def producer_suites(root: Path = ROOT, worker: Path | None = None) -> set[str]:
    worker = worker or Path(__file__).resolve().parent / "run.sbatch"
    runners = suite_runners(root, worker)
    producers, unknown = set(), set()
    for suite, runner in runners.items():
        writes, unclassified = writes_case_status(root, runner, set(runners.values()))
        unknown |= unclassified
        if writes:
            producers.add(suite)
    if unknown:
        raise ScanError(
            "unclassified sources reachable from a CPU runner (read each, then make its "
            f"write visible or add it to NON_PRODUCERS): {', '.join(sorted(unknown))}"
        )
    return producers


def main(argv: list[str]) -> int:
    if len(argv) > 2:
        print("usage: case_status_producers.py [repo-root [worker]]", file=sys.stderr)
        return 2
    root = Path(argv[0]).resolve() if argv else ROOT
    worker = Path(argv[1]).resolve() if len(argv) > 1 else None
    try:
        print("\n".join(sorted(producer_suites(root, worker))))
    except ScanError as error:
        print(f"ERROR: case_status producer scan: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

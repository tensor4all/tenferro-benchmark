"""Deterministic, offline acceptance of benchmark result bundles.

Network/run identity acquisition belongs to the driver. This module never
executes artifact contents and validates the complete bundle before writes.

The acceptance receipt is also written here, because every path that publishes
``result/<profile>/<suite>.summary.json`` writes one: the driver from a validated
bundle, and a runner or republish from the page it rendered.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

if __package__:
    from .check_gpu_run import digest
else:
    from check_gpu_run import digest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import superseded_rows
from result_status import FAILED_STATUSES, SUPERSEDED_STATUS, case_outcomes

REPOSITORY = 'tensor4all/tenferro-benchmark'
WORKFLOWS = {
    '.github/workflows/benchmark-nightly-mac-cpu.yml': ('mac-cpu', 'mac-cpu-benchmark-results'),
    '.github/workflows/benchmark-nightly-linux-cpu.yml': ('amd-cpu', 'linux-cpu-benchmark-results'),
    '.github/workflows/benchmark-runpod-gpu.yml': ('nvidia-gpu', 'runpod-gpu-benchmark'),
}

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# Retired profiles keep their committed reports as history but may never
# publish again, not even through a bundle replayed from an older run.
RETIRED_PROFILES = frozenset({'linux-cpu'})

# The readback report is a manual review artifact, never an automatic result. The
# run name continues with its purpose marker ([purpose=... target=...]), so the
# match is a prefix.
READBACK_TITLE = 'RunPod readback (manual report)'


def instant(value: str) -> datetime:
    # A timestamp of another type records no instant: ``.replace`` raised
    # AttributeError out of a caller that reports a ValueError.
    if not isinstance(value, str):
        raise ValueError('Collection timestamp is not a string')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Collection timestamp must include a timezone')
    return parsed.astimezone(timezone.utc)


def safe_file(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or '\\' in relative
            or any(part in ('', '.', '..') for part in relative.split('/'))):
        raise ValueError(f'Unsafe bundle path: {relative}')
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symlink in bundle: {relative}')
    if not current.resolve().is_relative_to(root.resolve()) or not current.is_file():
        raise ValueError(f'Missing or unsafe file: {relative}')
    return current


# What a publish carries from the receipt it replaces: the run identity
# (``harness_commit``, ``source``) and the coverage, none of which it can derive
# from the page it renders.
CAMPAIGN_RECEIPT_KEYS = ('schema_version', 'target_profile', 'suite_id', 'collected_at',
                         'harness_commit', 'source', 'status', 'case_outcomes', 'missing_suites')


def acceptance_receipt(profile: str, suite: str, collected_at: str, tenferro_commit: str,
                       hardware: dict, files: dict[str, str]) -> dict:
    """The receipt of one published suite: ``files`` maps every published path to its sha256.

    The driver adds the run it accepted (``harness_commit``, ``source``, coverage);
    a runner that publishes a page from its own run record records the decision only.
    """
    return {'schema_version': 1, 'target_profile': profile, 'suite_id': suite,
            'collected_at': collected_at, 'tenferro_commit': tenferro_commit,
            'hardware': hardware, 'files': files}


def publish_receipt(report: Path, root: Path = REPOSITORY_ROOT) -> Path:
    """Write the acceptance receipt of a published page and return its path.

    Called by every path that writes ``result/<profile>/<suite>.summary.json``, which
    is why ``scripts/ci/gpu_bench_results.py`` needs one rule: a revision is a
    publish when the receipt committed with it holds the sidecar's sha256.  The
    suite is the page's own path, which is the identity the driver records too.
    """
    report = Path(report)
    summary = report.with_suffix('.summary.json')
    document = json.loads(summary.read_text())
    parts = report.resolve().relative_to(Path(root).resolve()).parts
    files = {path.resolve().relative_to(Path(root).resolve()).as_posix(): digest(path)
             for path in (report, summary)}
    receipt = acceptance_receipt(parts[1], f'{parts[2]}/{Path(parts[3]).stem}',
                                 document['timestamp'], document['tenferro_commit'],
                                 document['hardware'], files)
    path = report.with_suffix('.provenance.json')
    # A runner publish replaces the page, and with it the receipt that recorded the
    # campaign which produced the previous page. The campaign's coverage inventory is
    # the only record of the suites it did not collect, so carry it forward: without
    # it the dashboard's coverage warning disappears the moment anything is
    # republished. The nested receipt describes the campaign, not this page.
    if path.is_file():
        try:
            previous = json.loads(path.read_text())
        except json.JSONDecodeError:
            previous = {}
        if isinstance(previous, dict) and previous.get('source'):
            sidecar = next((name for name in files if name.endswith('.summary.json')), None)
            if sidecar and (previous.get('files') or {}).get(sidecar) == files[sidecar]:
                # The same sidecar, published again: these are the same measurements,
                # and only the rendering may have changed. Rewriting the receipt must
                # not demote the run that produced them — its harness commit, its
                # source, its recorded failure and its coverage stay where the
                # dashboard and the replay check read them.
                receipt.update({key: previous[key] for key in CAMPAIGN_RECEIPT_KEYS
                                if key in previous and key != 'schema_version'})
                # This publish rewrote the page, not the run record the driver also
                # digested. Keep those entries and refresh the page's own, or the
                # receipt no longer matches the digest map it is a receipt for, and
                # replaying the bundle it records conflicts with it.
                receipt['files'] = {**(previous.get('files') or {}), **files}
            else:
                receipt['campaign'] = {key: value for key, value in previous.items()
                                       if key in CAMPAIGN_RECEIPT_KEYS}
        elif isinstance(previous, dict) and isinstance(previous.get('campaign'), dict):
            # The second publish over the same page sees the carried campaign, not
            # the campaign's own receipt: keep carrying it, or it dies with the page.
            receipt['campaign'] = previous['campaign']
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return path


def validate_source_run(run: dict) -> None:
    """Check run eligibility before artifact discovery, including manual dispatch."""
    workflow = run.get('path')
    if (run.get('repository', {}).get('full_name') != REPOSITORY
            or run.get('head_repository', {}).get('full_name') != REPOSITORY
            or run.get('head_branch') != 'main'
            or run.get('status') != 'completed' or workflow not in WORKFLOWS
            or (run.get('display_title') or '').startswith(READBACK_TITLE)):
        raise ValueError('Run is not an eligible canonical main benchmark workflow (fork/readback excluded)')
    if run.get('conclusion') not in ('success', 'failure'):
        raise ValueError(f"Run conclusion must be success or failure, not {run.get('conclusion')!r}")


def source_from_api(run: dict, artifact: dict) -> tuple[str, dict]:
    validate_source_run(run)
    workflow = run['path']
    profile, prefix = WORKFLOWS[workflow]
    names = {f"{prefix}-{run['id']}", f"{prefix}-{run['id']}-attempt{run['run_attempt']}"}
    diagnostics = {
        'amd-cpu': f"linux-cpu-benchmark-diagnostics-{run['id']}",
        'mac-cpu': f"mac-cpu-benchmark-diagnostics-{run['id']}",
        'nvidia-gpu': f"runpod-gpu-diagnostics-{run['id']}",
    }
    if run['conclusion'] == 'failure':
        names.add(diagnostics[profile])
    if artifact.get('expired') or artifact['name'] not in names:
        raise ValueError('Artifact is expired or has an unexpected name')
    if instant(artifact['created_at']) < instant(run['run_started_at']):
        raise ValueError('Artifact predates the selected run attempt')
    artifact_run = artifact.get('workflow_run') or {}
    if artifact_run.get('id') != run['id'] or artifact_run.get('head_sha') != run['head_sha']:
        raise ValueError('Artifact does not belong to the selected source run')
    source = {
        'repository': REPOSITORY, 'workflow_path': workflow, 'head_branch': 'main',
        'head_sha': run['head_sha'], 'run_id': run['id'], 'run_attempt': run['run_attempt'],
        'artifact_id': artifact['id'], 'run_started_at': run['run_started_at'], 'run_url': f"https://github.com/{REPOSITORY}/actions/runs/{run['id']}",
        'artifact_url': f"https://github.com/{REPOSITORY}/actions/runs/{run['id']}/artifacts/{artifact['id']}",
        'created_at': artifact['created_at'], 'expires_at': artifact['expires_at'],
        'digest': artifact.get('digest'), 'conclusion': run['conclusion'],
        'artifact_name': artifact['name'],
        'artifact_kind': 'diagnostics' if artifact['name'] == diagnostics[profile] else 'results',
        'event': run.get('event'),
    }
    for key in ('run_id', 'run_attempt', 'artifact_id'):
        if type(source[key]) is not int or source[key] < 1:
            raise ValueError(f'Invalid source identity: {key}')
    if not re.fullmatch('[0-9a-f]{40}', source['head_sha']):
        raise ValueError('Invalid source revision')
    return profile, source


def validate_summary(document: dict, profile: str, entry: dict) -> None:
    # Version 2 adds the recorded source runs and timing policy; the identity
    # and row checks below are the same for both versions.
    if document.get('schema_version') not in (1, 2):
        raise ValueError('Unsupported summary schema')
    for key, expected in [('target_profile', profile), ('suite_id', entry['suite_id']),
                          ('tenferro_commit', entry['tenferro_commit']), ('hardware', entry['hardware'])]:
        if document.get(key) != expected:
            raise ValueError(f'Summary does not match manifest: {key}')
    if instant(document['timestamp']) != instant(entry['timestamp']):
        raise ValueError('Summary timestamp mismatch')
    if not re.fullmatch('[0-9a-f]{40}', entry['tenferro_commit']):
        raise ValueError('Invalid measured revision')
    hardware = entry['hardware']
    if profile == 'nvidia-gpu':
        # Any A100 (PCIe/SXM4, 40/80 GB) is standard; the exact model is recorded.
        if not ' '.join(str(hardware.get('gpu', '')).lower().split()).startswith('nvidia a100'):
            raise ValueError('Only NVIDIA A100 results may publish')
    elif not (hardware.get('host') or hardware.get('cpu')):
        raise ValueError('CPU hardware identity is missing')
    expected = [tuple(row) for row in entry['expected_rows']]
    if not expected or len(set(expected)) != len(expected) or any(len(row) != 3 for row in expected):
        raise ValueError('Invalid expected summary identities')
    seen = set()
    for row in document['rows']:
        key = (row['case'], row.get('group', ''), row['backend'])
        if key in seen:
            raise ValueError(f'Duplicate summary row: {key}')
        seen.add(key)
        if row['status'] == 'ok':
            value = row.get('median')
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or row.get('verified') is not True:
                raise ValueError(f'Invalid or unverified measurement: {key}')
            iqr = row.get('iqr')
            if iqr is not None and (type(iqr) not in (int, float) or not math.isfinite(iqr) or iqr < 0):
                raise ValueError(f'Invalid timing IQR: {key}')
        else:
            status = row['status']
            explained_skip = status in ('unsupported', 'skipped') or str(status).startswith('unsupported:')
            if (not explained_skip and status not in FAILED_STATUSES
                    or explained_skip and not row.get('reason')
                    or row.get('median') is not None or row.get('iqr') is not None):
                raise ValueError(f'Incomplete or unexplained row: {key}')
    if seen != set(expected):
        raise ValueError('Missing/unexpected rows')
    schema = Path(__file__).resolve().parents[2] / 'schemas/report-summary.schema.json'
    # Imported here so a publisher can write a receipt without the validator's
    # schema dependency being installed (the runners only need this module).
    import jsonschema

    try:
        jsonschema.validate(document, json.loads(schema.read_text()))
    except jsonschema.ValidationError as error:
        raise ValueError(f'Invalid summary schema: {error.message}') from error


def validate_bundle(bundle: Path, profile: str, source: dict,
                    only_suite: str | None = None) -> list[tuple[dict, dict[str, bytes]]]:
    """Validate the bundle, or one suite of it when `only_suite` is given.

    Validating a single suite lets the packager attribute a failure to the suite
    that caused it without reading the message text: a suite is retried on its
    own, and a bundle that cannot say which suite is broken is no reason to
    withhold the suites that can be read.
    """
    if profile == 'nvidia-gpu':
        if __package__:
            from .gpu_ingestion_adapter import adapt_publication
        else:
            from gpu_ingestion_adapter import adapt_publication
        manifest = adapt_publication(bundle, source, only_suite=only_suite)
    else:
        manifest = json.loads(safe_file(bundle, 'ingestion.json').read_text())
    if manifest.get('target_profile') in RETIRED_PROFILES or profile in RETIRED_PROFILES:
        raise ValueError('Retired target profile cannot publish: %s' % (manifest.get('target_profile') or profile))
    if manifest.get('schema_version') != 1 or manifest.get('target_profile') != profile:
        raise ValueError('Invalid ingestion manifest')
    if manifest.get('harness_commit') != source['head_sha']:
        raise ValueError('Bundle harness commit does not match source run')
    entries = manifest['suites']
    if only_suite is not None:
        entries = [entry for entry in entries if entry.get('suite_id') == only_suite]
        if not entries:
            raise ValueError(f'{only_suite}: not in the bundle')
    if not entries:
        raise ValueError('Empty bundle')
    missing = manifest.get('missing_suites', [])
    if (not isinstance(missing, list) or any(not isinstance(suite, str) for suite in missing)
            or len(set(missing)) != len(missing)
            or any(not re.fullmatch(r'(cpu|gpu)/[a-z0-9][a-z0-9_.-]*', suite) for suite in missing)
            or set(missing) & {entry['suite_id'] for entry in entries}):
        raise ValueError('Invalid missing-suite inventory')
    validated = []
    seen = set()
    for entry in entries:
        suite = entry['suite_id']
        family = 'gpu' if profile == 'nvidia-gpu' else 'cpu'
        if not re.fullmatch(f'{family}/[a-z0-9][a-z0-9_.-]*', suite) or suite.split('/')[1] in ('.', '..') or suite in seen:
            raise ValueError('Invalid or duplicate suite')
        seen.add(suite)
        run_directory = entry['run_directory']
        prefix = f'data/results/{profile}/{suite}/'
        if not run_directory.startswith(prefix) or not re.fullmatch(r'\d{8}_\d{6}', run_directory[len(prefix):]):
            raise ValueError('Invalid run directory')
        report = f'result/{profile}/{suite}.md'
        summary = f'result/{profile}/{suite}.summary.json'
        files = entry['files']
        required = {report, summary, f'{run_directory}/report.md', f'{run_directory}/report.summary.json', f'{run_directory}/run.yaml'}
        if not required.issubset(files):
            raise ValueError('Required bundle files are missing')
        for relative, expected in files.items():
            if relative not in (report, summary) and not relative.startswith(run_directory + '/'):
                raise ValueError('Undeclared file scope')
            path = safe_file(bundle, relative)
            if not re.fullmatch('[0-9a-f]{64}', expected) or digest(path) != expected:
                raise ValueError(f'Digest mismatch: {relative}')
        payload = {relative: safe_file(bundle, relative).read_bytes() for relative in (report, summary)}
        if payload[report] != safe_file(bundle, f'{run_directory}/report.md').read_bytes() or payload[summary] != safe_file(bundle, f'{run_directory}/report.summary.json').read_bytes():
            raise ValueError('Published report/summary differ from run copies')
        document = json.loads(payload[summary])
        if profile != 'nvidia-gpu':
            if __package__:
                from .cpu_ingestion_adapter import rebuild_cpu
            else:
                from cpu_ingestion_adapter import rebuild_cpu
            if rebuild_cpu(bundle, entry, profile, source) != document:
                raise ValueError('CPU summary differs from raw inputs')
        if 'run_started_at' in source and not (instant(source['run_started_at']) <= instant(entry['timestamp']) <= instant(source['created_at'])):
            raise ValueError('Collection timestamp is outside the source run attempt')
        validate_summary(document, profile, entry)
        receipt = acceptance_receipt(profile, suite, entry['timestamp'],
                                     entry['tenferro_commit'], entry['hardware'], files)
        receipt.update(harness_commit=manifest['harness_commit'], source=source)
        outcomes = case_outcomes(document['rows'])
        missing = manifest.get('missing_suites', [])
        receipt.update(status='partial' if (any(item['count'] for item in outcomes.values())
                                           or missing or source.get('conclusion') == 'failure') else 'complete',
                       case_outcomes=outcomes, missing_suites=missing)
        validated.append((receipt, payload))
    return validated


def order_key(receipt: dict) -> tuple:
    source = receipt['source']
    return (instant(receipt['collected_at']), source['run_id'], source['run_attempt'], source['artifact_id'])



def _preserve_gpu_superseded(root: Path, base: str, payload: dict[str, bytes], receipt: dict):
    """Carry historical superseded rows into a newly ingested GPU publication.

    The weekly GPU run collects the current layout-paired cases only, while the
    published page also keeps pre-#626 legacy rows (benchmarks/superseded-rows.yaml).
    Those rows live only in the published summary, so merge them into the new
    summary, page, and acceptance receipt instead of dropping them.
    """
    report = base + '.md'
    summary = base + '.summary.json'
    old_report = root / report
    old_summary = root / summary
    if (report not in payload or summary not in payload
            or not old_report.is_file() or not old_summary.is_file()):
        return payload, receipt
    previous = json.loads(old_summary.read_text())
    if not any(row.get('status') == SUPERSEDED_STATUS for row in previous.get('rows', [])):
        return payload, receipt
    current = json.loads(payload[summary].decode('utf-8'))
    document, carried = superseded_rows.carry_document_rows(previous, current)
    if not carried:
        return payload, receipt
    new_summary = (json.dumps(document, indent=2) + '\n').encode('utf-8')
    new_markdown = superseded_rows.carry_markdown_rows(
        old_report.read_text(encoding='utf-8'),
        payload[report].decode('utf-8'),
        carried,
    ).encode('utf-8')
    new_payload = dict(payload)
    new_payload[summary] = new_summary
    new_payload[report] = new_markdown
    new_receipt = copy.deepcopy(receipt)
    files = new_receipt.setdefault('files', {})
    files[summary] = hashlib.sha256(new_summary).hexdigest()
    files[report] = hashlib.sha256(new_markdown).hexdigest()
    return new_payload, new_receipt


def plan_updates(root: Path, validated: list[tuple[dict, dict[str, bytes]]]) -> tuple[dict[str, bytes], dict[str, str]]:
    updates, decisions = {}, {}
    for receipt, payload in validated:
        suite = receipt['suite_id']
        base = f"result/{receipt['target_profile']}/{suite}"
        relative = base + '.provenance.json'
        path = root / relative
        published_payload = payload
        published_receipt = receipt
        if receipt['target_profile'] == 'nvidia-gpu':
            published_payload, published_receipt = _preserve_gpu_superseded(
                root, base, payload, receipt
            )
        decision = 'accepted'
        if path.exists():
            previous = json.loads(path.read_text())
            if 'source' not in previous:
                # A receipt a runner wrote records the published page, not a run, so
                # it orders by collection time alone; a candidate older than it is stale.
                if instant(previous['collected_at']) >= instant(published_receipt['collected_at']):
                    decision = 'stale'
            else:
                old, new = order_key(previous), order_key(published_receipt)
                if old == new:
                    immutable = ('schema_version', 'target_profile', 'suite_id', 'collected_at', 'harness_commit', 'tenferro_commit', 'hardware', 'files')
                    if any(previous.get(key) != published_receipt.get(key) for key in immutable) or previous['source'].get('head_sha') != published_receipt['source'].get('head_sha'):
                        raise ValueError('Identical source key has conflicting content')
                    # Detect manual divergence instead of claiming a false duplicate.
                    if any(not (root / name).exists() or (root / name).read_bytes() != value for name, value in published_payload.items()):
                        raise ValueError('Committed result diverges from accepted provenance')
                    decision = 'duplicate'
                elif old > new:
                    decision = 'stale'
        elif (root / (base + '.summary.json')).exists():
            legacy = json.loads((root / (base + '.summary.json')).read_text())
            if instant(legacy['timestamp']) >= instant(published_receipt['collected_at']):
                decision = 'stale'
        decisions[suite] = decision
        if decision == 'accepted':
            updates.update(published_payload)
            updates[relative] = (json.dumps(published_receipt, indent=2, sort_keys=True) + '\n').encode()
    return updates, decisions


def main(argv=None) -> int:
    """Write the acceptance receipt for each published page named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('report', type=Path, nargs='+',
                        help='published report; its .summary.json sibling is the sidecar')
    parser.add_argument('--root', type=Path, default=REPOSITORY_ROOT,
                        help='repository root the receipt paths are relative to')
    args = parser.parse_args(argv)
    for report in args.report:
        print(publish_receipt(report, args.root))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

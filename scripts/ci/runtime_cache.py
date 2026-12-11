"""Reuse the verified GPU runtime archive from the RunPod network volume.

The prepared runtime is an immutable bundle identified by the archive digest
(``GPU_RUNTIME_SHA256``). Every pod used to receive it again through the
artifact transfer, even when the previous pod on the same volume had already
verified the identical bytes. The volume therefore keeps

    <mount>/runtime/<sha256>/runtime.tar.zst
    <mount>/runtime/<sha256>/runtime.json

and a pod whose expected digest matches copies that entry into
``_gpu_environment`` instead of fetching the artifacts.

The trust boundary does not move. A reused archive is copied, then
``gpu_environment.py verify`` still checks the manifest identity against the
current checkout, the recorded ``archive_sha256`` against ``GPU_RUNTIME_SHA256``
and the SHA-256 of the bytes on disk. Only a verified archive is written back,
and a write is re-hashed by the next pod before it is extracted. Nothing here
can make an unverified archive reach ``/opt``.

Generations are kept at two (the current digest and the newest other one) so a
re-pin still has the previous runtime available; that is about 8.6 GiB of the
20 GiB volume for ~4.3 GiB archives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

# Stdlib only: this module runs on the pod before any Python environment is
# restored, so it must not import the YAML-based cache helpers.

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'scripts/ci/runpod_config.json'
DEFAULT_MOUNT = '/opt/bench-cache'
DEFAULT_BUNDLE = Path('_gpu_environment')
RUNTIME_DIR = 'runtime'
ARCHIVE = 'runtime.tar.zst'
MANIFEST = 'runtime.json'
# One current generation plus one previous; see the module docstring.
KEEP_PREVIOUS = 1
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class CacheError(RuntimeError):
    pass


def mount_path(mount: str | None = None, config_path: Path = DEFAULT_CONFIG) -> str:
    """The volume mount path: explicit argument, then the RunPod configuration."""
    if mount:
        return mount
    try:
        config = json.loads(Path(config_path).read_text())
    except (OSError, ValueError):
        return DEFAULT_MOUNT
    return str(config.get('network_volume_mount_path') or DEFAULT_MOUNT)


def sha256_of(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _expect_sha(sha256: str) -> str:
    value = (sha256 or '').strip().lower()
    if not _SHA256.match(value):
        raise CacheError(f'not a sha256 digest: {sha256!r}')
    return value


def root_dir(mount: str | None = None, config_path: Path = DEFAULT_CONFIG) -> Path:
    return Path(mount_path(mount, config_path)) / RUNTIME_DIR


def entry_dir(mount: str | None, sha256: str, config_path: Path = DEFAULT_CONFIG) -> Path:
    return root_dir(mount, config_path) / _expect_sha(sha256)


def cache_enabled(mount: str | None = None, config_path: Path = DEFAULT_CONFIG) -> bool:
    """The volume is usable only when its mount point exists and is a directory.

    An unmounted network volume is not an error: the run downloads the runtime
    exactly as it did before this cache existed.
    """
    root = root_dir(mount, config_path)
    try:
        return root.parent.is_dir()
    except OSError:
        return False


def status(mount: str | None, sha256: str, config_path: Path = DEFAULT_CONFIG) -> str:
    """``hit``, ``miss`` or ``disabled`` without copying anything."""
    sha256 = _expect_sha(sha256)
    if not cache_enabled(mount, config_path):
        return 'disabled'
    entry = entry_dir(mount, sha256, config_path)
    archive = entry / ARCHIVE
    manifest = entry / MANIFEST
    try:
        if not archive.is_file() or not manifest.is_file():
            return 'miss'
        with archive.open('rb'):
            pass
        document = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return 'miss'
    if not isinstance(document, dict) or document.get('archive_sha256') != sha256:
        return 'miss'
    return 'hit'


def _install(source: Path, destination: Path) -> None:
    """Copy one file atomically so a killed pod cannot leave a half archive."""
    temporary = destination.with_name(f'.{destination.name}.partial-{os.getpid()}')
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def lookup(
    mount: str | None,
    sha256: str,
    bundle: Path = DEFAULT_BUNDLE,
    config_path: Path = DEFAULT_CONFIG,
) -> str:
    """Copy a cached runtime into ``bundle``; return the ``status`` that matched."""
    state = status(mount, sha256, config_path)
    if state != 'hit':
        return state
    entry = entry_dir(mount, sha256, config_path)
    bundle = Path(bundle)
    created_bundle = not bundle.exists()
    had_archive = (bundle / ARCHIVE).exists()
    had_manifest = (bundle / MANIFEST).exists()
    try:
        bundle.mkdir(parents=True, exist_ok=True)
        _install(entry / ARCHIVE, bundle / ARCHIVE)
        _install(entry / MANIFEST, bundle / MANIFEST)
    except OSError:
        if not had_archive:
            (bundle / ARCHIVE).unlink(missing_ok=True)
        if not had_manifest:
            (bundle / MANIFEST).unlink(missing_ok=True)
        if created_bundle:
            try:
                bundle.rmdir()
            except OSError:
                pass
        return 'miss'
    return state


def prune(root: Path, current: str, keep_previous: int = KEEP_PREVIOUS) -> list[str]:
    """Delete generations other than ``current`` and the newest ``keep_previous``.

    Deletion is per generation directory; nothing inside a kept entry is touched.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    others = []
    for entry in root.iterdir():
        if entry.name == current or not entry.is_dir():
            continue
        try:
            stamp = entry.stat().st_mtime
        except OSError:
            continue
        others.append((stamp, entry.name, entry))
    others.sort(key=lambda item: (item[0], item[1]), reverse=True)
    removed = []
    for _stamp, name, path in others[keep_previous:]:
        shutil.rmtree(path, ignore_errors=True)
        removed.append(name)
    return sorted(removed)


def store(
    mount: str | None,
    sha256: str,
    bundle: Path = DEFAULT_BUNDLE,
    config_path: Path = DEFAULT_CONFIG,
    keep_previous: int = KEEP_PREVIOUS,
) -> bool:
    """Write a **verified** bundle back as one generation; ``False`` when skipped."""
    sha256 = _expect_sha(sha256)
    if not cache_enabled(mount, config_path):
        return False
    bundle = Path(bundle)
    archive = bundle / ARCHIVE
    manifest = bundle / MANIFEST
    if not archive.is_file() or not manifest.is_file():
        raise CacheError(f'{bundle} has no verified {ARCHIVE}/{MANIFEST} to store')
    root = root_dir(mount, config_path)
    root.mkdir(parents=True, exist_ok=True)
    required = archive.stat().st_size + manifest.stat().st_size
    # Prune before writing: a re-pin frees the older generation first, which
    # keeps two ~4.3 GiB archives inside the 20 GiB volume.
    removed = prune(root, sha256, keep_previous)
    free = shutil.disk_usage(root).free
    if free < required:
        print(f'runtime cache: not stored ({free} bytes free, {required} needed)')
        return False
    temporary = root / f'.{sha256}.partial-{os.getpid()}'
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir()
    try:
        shutil.copyfile(archive, temporary / ARCHIVE)
        shutil.copyfile(manifest, temporary / MANIFEST)
    except OSError as error:
        shutil.rmtree(temporary, ignore_errors=True)
        raise CacheError(f'cannot write {temporary}: {error}') from error
    entry = entry_dir(mount, sha256, config_path)
    if entry.exists():
        shutil.rmtree(entry, ignore_errors=True)
    temporary.replace(entry)
    print(f'runtime cache: stored {sha256} (removed {len(removed)} older generation(s))')
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('status', 'probe', 'lookup', 'store'):
        command = commands.add_parser(name)
        command.add_argument('--sha256', required=True)
        command.add_argument('--mount', default='',
                             help='volume mount path (default: runpod_config.json)')
        command.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
        command.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        command.add_argument('--keep-previous', type=int, default=KEEP_PREVIOUS)
        if name == 'probe':
            command.add_argument('--github-output', type=Path,
                                 help='append hit=<true|false> here ($GITHUB_OUTPUT)')
    mount_cmd = commands.add_parser('mount-path')
    mount_cmd.add_argument('--mount', default='',
                           help='volume mount path (default: runpod_config.json)')
    mount_cmd.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        if args.command == 'mount-path':
            print(mount_path(args.mount, args.config))
            return 0
        if args.command in ('status', 'probe'):
            state = status(args.mount, args.sha256, args.config)
            print(f'runtime cache: {state}')
            if args.command == 'probe' and args.github_output is not None:
                hit = 'true' if state == 'hit' else 'false'
                with Path(args.github_output).open('a', encoding='utf-8') as stream:
                    stream.write(f'hit={hit}\nstatus={state}\n')
            return 0
        if args.command == 'lookup':
            state = lookup(args.mount, args.sha256, args.bundle, args.config)
            print(f'runtime cache: {state}', file=sys.stderr)
            print(state)
            return 0
        if store(args.mount, args.sha256, args.bundle, args.config, args.keep_previous):
            print('runtime cache: stored')
        else:
            print('runtime cache: not stored')
        return 0
    except CacheError as error:
        print(f'runtime cache: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

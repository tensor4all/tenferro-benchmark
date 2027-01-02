#!/usr/bin/env python3
"""Resolve bench host settings from campaign_toolkit's host table.

Wraps ``campaign_toolkit.hosts`` so shell drivers in ``scripts/evo2/`` read the
SSH route, expected hostname, and work root from the single host table instead
of hard-coding ``evo2`` or ``$HOME/work``.

Route precedence matches ``campaign_toolkit.submit``:
CLI ``--ssh-route`` > CLI ``--host`` > host ``ssh_route_env`` > table alias.

Set ``BENCH_HOSTS_FILE`` (or pass ``--hosts-file``) in tests to exercise a
custom host table with a made-up second host.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping

from campaign_toolkit import hosts


def _load_hosts(hosts_file: str | Path | None = None) -> tuple[dict[str, hosts.Host], str]:
    override = hosts_file or os.environ.get("BENCH_HOSTS_FILE")
    if override:
        return hosts._load_table(Path(override))
    return dict(hosts.HOSTS), hosts.DEFAULT_HOST


def _find_in_table(
    table: Mapping[str, hosts.Host],
    value: str | None,
    env: Mapping[str, str],
) -> hosts.Host | None:
    if value is None:
        return None
    key = str(value).strip()
    if not key:
        return None
    if key in table:
        return table[key]
    static_matches = [entry for entry in table.values() if entry.ssh_route == key]
    if len(static_matches) == 1:
        return static_matches[0]
    if len(static_matches) > 1:
        names = ", ".join(entry.name for entry in static_matches)
        raise hosts.HostError(
            f"SSH route {key!r} matches multiple bench hosts ({names}); pass --host <name>"
        )
    env_dict = dict(env)
    env_matches = [
        entry for entry in table.values() if hosts.ssh_route(entry, env=env_dict) == key
    ]
    if len(env_matches) == 1:
        return env_matches[0]
    if len(env_matches) > 1:
        names = ", ".join(entry.name for entry in env_matches)
        raise hosts.HostError(
            f"SSH route {key!r} matches multiple bench hosts ({names}); pass --host <name>"
        )
    return None


def expand_work_root(work_root: str, env: Mapping[str, str] | None = None) -> str:
    values = os.environ if env is None else env
    home = str(values.get("HOME") or "").rstrip("/")
    root = work_root.rstrip("/")
    if root == "$HOME" and home:
        return home
    if root.startswith("$HOME/") and home:
        return f"{home}/{root[len('$HOME/'):]}"
    if root == "~" and home:
        return home
    if root.startswith("~/") and home:
        return f"{home}/{root[2:]}"
    return root


def resolve_host_config(
    *,
    host_name: str | None = None,
    ssh_route: str | None = None,
    hosts_file: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    values = os.environ if env is None else env
    table, default_name = _load_hosts(hosts_file)
    default_entry = table[default_name]

    cli_host = str(host_name).strip() if host_name is not None and str(host_name).strip() else None
    cli_route = str(ssh_route).strip() if ssh_route is not None and str(ssh_route).strip() else None

    entry: hosts.Host
    if cli_host is not None:
        if cli_host not in table:
            known = ", ".join(table)
            raise hosts.HostError(
                f"unknown bench host {cli_host!r}; known hosts: {known} "
                f"(add an entry to campaign_toolkit/hosts.yaml; "
                f"for an SSH route override pass --host <name> --ssh-route <route>)"
            )
        entry = table[cli_host]
    elif cli_route is not None:
        matched = _find_in_table(table, cli_route, values)
        if matched is None:
            known = ", ".join(table)
            raise hosts.HostError(
                f"SSH route {cli_route!r} does not match any bench host in the host table "
                f"(known hosts: {known}); pass --host <name> with --ssh-route {cli_route!r}"
            )
        entry = matched
    else:
        entry = default_entry

    resolved_route = cli_route if cli_route is not None else hosts.ssh_route(entry, env=dict(values))
    work_root = entry.work_root.rstrip("/")
    return {
        "name": entry.name,
        "ssh_route": resolved_route,
        "hostname": entry.hostname,
        "hardware_profile": entry.hardware_profile,
        "work_root": work_root,
        "work_root_expanded": expand_work_root(work_root, values),
        "default_host": default_name,
    }


def check_hostname_against_table(
    host_name: str | None,
    observed: str | None,
    *,
    hosts_file: str | Path | None = None,
) -> str:
    table, default_name = _load_hosts(hosts_file)
    key = default_name if host_name is None or not str(host_name).strip() else str(host_name).strip()
    if key not in table:
        known = ", ".join(table)
        raise hosts.HostError(f"unknown bench host {host_name!r}; known hosts: {known}")
    entry = table[key]
    hosts.check_hostname(entry, observed)
    return entry.hostname


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("field", nargs="?", default="all",
                    help="name, ssh_route, hostname, hardware_profile, work_root, work_root_expanded, default_host, or all")
    ap.add_argument("--host", default=None, help="bench host short name from campaign_toolkit/hosts.yaml")
    ap.add_argument("--ssh-route", default=None, help="SSH route override")
    ap.add_argument("--hosts-file", default=None, help="optional hosts.yaml path override")
    ap.add_argument("--check-hostname", metavar="OBSERVED", default=None,
                    help="verify OBSERVED matches the expected hostname in the host table")
    ap.add_argument("--format", choices=("value", "json", "lines"), default="value")
    args = ap.parse_args(argv)

    try:
        if args.check_hostname is not None:
            expected = check_hostname_against_table(
                args.host, args.check_hostname, hosts_file=args.hosts_file
            )
            label = args.host or resolve_host_config(hosts_file=args.hosts_file)["default_host"]
            print(f"{label}: hostname {expected}")
            return 0
        info = resolve_host_config(
            host_name=args.host,
            ssh_route=args.ssh_route,
            hosts_file=args.hosts_file,
        )
        if args.format == "json":
            print(json.dumps(info, indent=2, sort_keys=True))
            return 0
        if args.format == "lines":
            for key in ("name", "ssh_route", "hostname", "work_root", "work_root_expanded"):
                print(info[key])
            return 0
        if args.field == "all":
            for key in ("name", "ssh_route", "hostname", "hardware_profile", "work_root", "work_root_expanded"):
                print(f"{key}: {info[key]}")
            return 0
        if args.field not in info:
            raise hosts.HostError(f"unknown host field {args.field!r}")
        print(info[args.field])
        return 0
    except hosts.HostError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

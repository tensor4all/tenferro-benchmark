#!/usr/bin/env python3
"""Record the environment arm, Slurm/CPU allocation and command of one launch.

Usage:
  record_meta.py --out results/meta/fft.meta.txt --label fft --pin 0 \
      --idle-window 3 --idle-max-busy 0.05 --idle-result passed \
      -- taskset -c 0 /path/to/fft_cpu_overhead_gate
  record_meta.py --print-meta --label smoke -- taskset -c 0 /bin/true

The six thread-limit variables are recorded as SET=<value> or UNSET, and so is
every variable named with --extra-var (for variables the calling script sets).
"""
import argparse
import os
import platform
import shlex
import sys
import time

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def env_field(name):
    value = os.environ.get(name)
    if value is None:
        return "UNSET"
    return f"SET={value}"


def slurm_field(name):
    value = os.environ.get(name)
    return value if value else "UNSET"


def cpus_allowed_list():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "UNKNOWN"


def env_arm():
    values = [os.environ.get(name) for name in THREAD_VARS]
    if all(value is None for value in values):
        return "plain"
    if all(value == "1" for value in values):
        return "six-vars-1"
    return "custom"


def nproc(extra_args):
    import subprocess

    out = subprocess.check_output(["nproc", *extra_args], text=True).strip()
    return out


def build_lines(a):
    command = " ".join(shlex.quote(arg) for arg in a.command) if a.command else "UNSET"
    lines = [
        f"label={a.label}",
        f"start_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"host={platform.node()}",
        f"slurm_job_id={slurm_field('SLURM_JOB_ID')}",
        f"slurm_job_name={slurm_field('SLURM_JOB_NAME')}",
        f"slurm_partition={slurm_field('SLURM_JOB_PARTITION')}",
        f"slurm_cpus_per_task={slurm_field('SLURM_CPUS_PER_TASK')}",
        f"slurm_job_cpus_per_node={slurm_field('SLURM_JOB_CPUS_PER_NODE')}",
        f"nproc={nproc([])}",
        f"nproc_all={nproc(['--all'])}",
        f"cpus_allowed_list={cpus_allowed_list()}",
        f"env_arm={env_arm()}",
    ]
    for name in THREAD_VARS:
        lines.append(f"{name}={env_field(name)}")
    for name in a.extra_var or []:
        lines.append(f"{name}={env_field(name)}")
    if a.pin is not None:
        lines.append(f"pin={a.pin}")
    if a.idle_window is not None:
        lines.append(f"idle_window_s={a.idle_window}")
    if a.idle_max_busy is not None:
        lines.append(f"idle_max_busy={a.idle_max_busy}")
    if a.idle_result is not None:
        lines.append(f"idle_gate={a.idle_result}")
    lines.append(f"command={command}")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", help="write meta key=value lines to this file")
    p.add_argument("--print-meta", action="store_true",
                   help="print the meta key=value lines to stdout")
    p.add_argument("--label", required=True)
    p.add_argument("--pin", default=None)
    p.add_argument("--idle-window", default=None)
    p.add_argument("--idle-max-busy", default=None)
    p.add_argument("--idle-result", default=None)
    p.add_argument("--extra-var", action="append", default=[])
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command and a.command[0] == "--":
        a.command = a.command[1:]
    if not a.out and not a.print_meta:
        p.error("pass --out FILE or --print-meta")

    text = "\n".join(build_lines(a)) + "\n"
    if a.print_meta:
        sys.stdout.write(text)
    if a.out:
        parent = os.path.dirname(a.out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(a.out, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())


if __name__ == "__main__":
    main()

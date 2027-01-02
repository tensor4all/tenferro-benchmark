#!/usr/bin/env python3
"""Run one p454.5 first-touch cell on evo2 (or a reduced rehearsal).

Cells compare PR #3529 (main: ceb49844 vs merge base c8a999c2) and PR #3530
(redesign/one-route: 45d57007 vs base e28b504c) with identical harness
binaries built per revision.  Every invocation is a fresh process of the
harness binary, which writes one TSV row per (shape, rep) with host, nproc,
governor, boost, MHz, /proc/self/stat minflt, getrusage ru_minflt and digest.
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

REVS = {
    "main_base": "c8a999c25640421fcde013d720c242c5d0d6b6fd",
    "main_head": "ceb498444097f5a8b0bc3e494ea614bfcddf5666",
    "or_base": "e28b504c99660ccd70c4de75fd2aa16b11958847",
    "or_head": "45d57007763d0d966a194e937bc7790cb29eaf38",
}
PRS = {
    "main": ("main_base", "main_head"),
    "or": ("or_base", "or_head"),
}
BIN_NAME = {
    "main_base": "bench_main_base",
    "main_head": "bench_main_head",
    "or_base": "bench_or_base",
    "or_head": "bench_or_head",
}

HERO_SHAPE = "500x2000x250000"
SWEEP_SHAPES = (
    "500x2000x262,"      # 1,048,000 B < 1 MiB threshold
    "500x2000x263,"      # 1,052,000 B >= 1 MiB threshold
    "500x2000x1049,"     # 4 MiB (rounded up)
    "500x2000x4195,"     # 16 MiB
    "500x2000x16778,"    # 64 MiB
    "500x2000x67109,"    # 256 MiB
    "500x2000x268436"    # 1024 MiB
)


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_builds(bin_dir, tsv):
    builds = {}
    with open(tsv) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = row["build_label"]
            exe = Path(bin_dir) / BIN_NAME[label]
            if not exe.exists():
                raise SystemExit(f"missing binary {exe}")
            got = sha256_file(exe)
            if got != row["bin_sha256"]:
                raise SystemExit(f"sha mismatch for {label}: {got} != {row['bin_sha256']}")
            builds[label] = {
                "bin": str(exe),
                "bin_sha": got,
                "lock_sha": row["lock_sha256"],
                "git_head": row["git_head"],
            }
    for label in REVS:
        if label not in builds:
            raise SystemExit(f"missing build label {label} in {tsv}")
    return builds


def base_env():
    env = os.environ.copy()
    env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    for k in (
        "TENFERRO_FIRST_TOUCH_MODE",
        "TENFERRO_FIRST_TOUCH_MIN_BYTES",
        "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES",
    ):
        env.pop(k, None)
    return env


def arms_hero(pr):
    base, head = PRS[pr]
    return [
        (f"{pr}_base", base, "fresh", {}),
        (f"{pr}_head_off", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "off"}),
        (f"{pr}_head_touch", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "touch"}),
        (f"{pr}_head_kept", head, "kept", {"TENFERRO_FIRST_TOUCH_MODE": "off"}),
        (f"{pr}_aa1", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "touch"}),
        (f"{pr}_aa2", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "touch"}),
    ]


def arms3(pr):
    base, head = PRS[pr]
    return [
        (f"{pr}_base", base, "fresh", {}),
        (f"{pr}_head_off", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "off"}),
        (f"{pr}_head_touch", head, "fresh", {"TENFERRO_FIRST_TOUCH_MODE": "touch"}),
    ]


def arms_add(pr):
    base, head = PRS[pr]
    return arms3(pr) + [
        (f"{pr}_head_kept", head, "kept", {"TENFERRO_FIRST_TOUCH_MODE": "off"}),
    ]


def pin_for_threads(base_pin, threads):
    if not base_pin:
        return ""
    if base_pin == "0-15":
        if threads == 4:
            return "0-3"
        if threads == 8:
            return "0-7"
    return base_pin


def orders_for(rounds):
    if rounds == 4:
        return ["fwd", "rev", "rev", "fwd"]
    return ["fwd" if r % 2 == 0 else "rev" for r in range(rounds)]


class Runner:
    def __init__(self, args, builds):
        self.args = args
        self.builds = builds
        self.work = Path(args.work_dir)
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rows = self.out_dir / "rows.tsv"
        if self.rows.exists():
            self.rows.unlink()

    def gate(self, pin, label):
        if self.args.rehearse:
            return
        cmd = ["bash", str(self.work / "scripts" / "gate.sh"), pin, label]
        proc = subprocess.run(cmd, cwd=self.work, capture_output=True, text=True)
        with open(self.out_dir / "gate.log", "a") as f:
            f.write(f"[{ts()}] {label} rc={proc.returncode}\n{proc.stdout}{proc.stderr}\n")
        if proc.returncode != 0:
            raise SystemExit(f"gate failed for {label}: rc={proc.returncode}")

    def invoke(self, pr, arm_name, build_label, output_mode, env_over, suite, op,
               shapes, threads, round_idx, order, warmup=1, reps=1):
        b = self.builds[build_label]
        env = base_env()
        env.update(env_over)
        pin = pin_for_threads(self.args.pin, threads)
        cmd = [
            b["bin"],
            "--build-label", build_label,
            "--git-head", b["git_head"],
            "--gemm-head", "none",
            "--lock-sha", b["lock_sha"],
            "--bin-sha", b["bin_sha"],
            "--suite", suite,
            "--op", op,
            "--threads", str(threads),
            "--output-mode", output_mode,
            "--arm", arm_name,
            "--round", str(round_idx),
            "--order", order,
            "--reps", str(reps),
            "--warmup", str(warmup),
            "--out", str(self.rows),
            "--shapes", shapes,
        ]
        if pin:
            cmd = ["taskset", "-c", pin] + cmd
        print(f"[{ts()}] {suite} {arm_name} T={threads} round={round_idx} {order} shapes={shapes}", flush=True)
        subprocess.run(cmd, env=env, check=True)

    def run_set(self, pr, suite, op, arms, shapes, threads, rounds, warmup=1, reps=1):
        for r, order in enumerate(orders_for(rounds)):
            seq = arms if order == "fwd" else list(reversed(arms))
            # One 3 s idle gate before each round (the arm sweep of one round is
            # a single launch block; the node is exclusive).
            self.gate(self.args.pin, f"{suite}-{pr}-t{threads}-r{r}")
            for arm_name, build_label, output_mode, env_over in seq:
                self.invoke(pr, arm_name, build_label, output_mode, env_over,
                            suite, op, shapes, threads, r, order,
                            warmup=warmup, reps=reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cell",
        choices=["hero", "controls", "sweep", "serial", "sweep_4t8t", "k65_4t8t", "add_4t8t"],
        required=True,
    )
    ap.add_argument("--job", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--binaries-tsv", required=True)
    ap.add_argument("--pin", default="")
    ap.add_argument("--rehearse", action="store_true")
    args = ap.parse_args()

    builds = load_builds(args.bin_dir, args.binaries_tsv)
    runner = Runner(args, builds)
    cell = args.cell

    if args.rehearse:
        th16 = 4
        hero_shape = "500x200x4096"
        k_shapes = "500x64x4096,500x65x4096"
        add_shape = "500x200x4096"
        sweep_shapes = "500x200x4096"
        serial_shape = "500x200x4096"
        hero_rounds = 1
        ctl_rounds = 1
        sweep_rounds = 1
        serial_rounds = 1
    else:
        th16 = 16
        hero_shape = HERO_SHAPE
        k_shapes = "500x64x250000,500x65x250000"
        add_shape = HERO_SHAPE
        sweep_shapes = SWEEP_SHAPES
        serial_shape = "500x2000x62500"
        hero_rounds = 4
        ctl_rounds = 3
        sweep_rounds = 3
        serial_rounds = 3

    if cell == "hero":
        for pr in ("main", "or"):
            runner.run_set(pr, "hero", "dot", arms_hero(pr), hero_shape, th16, hero_rounds)
    elif cell == "controls":
        for pr in ("main", "or"):
            runner.run_set(pr, "k64_vs_k65", "dot", arms3(pr), k_shapes, th16, ctl_rounds)
            runner.run_set(pr, "add_control", "add", arms_add(pr), add_shape, th16, ctl_rounds)
    elif cell == "sweep":
        for pr in ("main", "or"):
            runner.run_set(pr, "dot_sweep", "dot", arms3(pr), sweep_shapes, th16, sweep_rounds)
    elif cell == "serial":
        for pr in ("main", "or"):
            runner.run_set(pr, "serial_1t", "dot", arms3(pr), serial_shape, 1, serial_rounds)
    elif cell == "sweep_4t8t":
        threads_list = (4,) if args.rehearse else (4, 8)
        rounds = 1 if args.rehearse else 5
        for th in threads_list:
            for pr in ("main", "or"):
                runner.run_set(pr, "dot_sweep", "dot", arms3(pr), SWEEP_SHAPES, th, rounds)
    elif cell == "k65_4t8t":
        threads_list = (4,) if args.rehearse else (4, 8)
        rounds = 1 if args.rehearse else 5
        for th in threads_list:
            for pr in ("main", "or"):
                runner.run_set(pr, "k64_vs_k65", "dot", arms3(pr), "500x65x250000", th, rounds)
    elif cell == "add_4t8t":
        threads_list = (4,) if args.rehearse else (4, 8)
        rounds = 1 if args.rehearse else 5
        for th in threads_list:
            for pr in ("main", "or"):
                runner.run_set(pr, "add_control", "add", arms_add(pr), HERO_SHAPE, th, rounds)

    print(f"[{ts()}] cell {cell} done job={args.job}", flush=True)


if __name__ == "__main__":
    main()

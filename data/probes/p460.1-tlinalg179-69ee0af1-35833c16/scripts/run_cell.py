#!/usr/bin/env python3
"""Run one T14 cell launch (one arm, one round, one thread count).

The runner drives the existing tenferro-benchmark binaries for the frozen
rows of scripts/rows.csv:
  - cpu/public_api       benchmark_cpu_public_api (direct/eager rows)
  - cpu/cpu_ops          publication_gate (eager, full profile)
  - cpu/perf_issues      perf_issue_case per case, plus mwe/cpu_followup for
                         the cpu_followup_mwe cases
  - cpu/overhead_smoke   perf_issue_case per case

Every row gets its value, status, host/nproc, binary SHA-256 and 1 ms MHz
statistics from the sampler pinned on an observer CPU.  Public-API and
cpu_ops per-row MHz windows come from T14_BEGIN/T14_END markers emitted by the
patched benchmark sources; each perf_issue_case / followup process is one row.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def percentile(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def expand_cpu_list(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def format_cpu_list(cpus):
    cpus = sorted(set(int(c) for c in cpus))
    if not cpus:
        return ""
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
            continue
        ranges.append((start, prev))
        start = prev = c
    ranges.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


class FreqSampler:
    def __init__(self, freq_path):
        self.freq_path = freq_path
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self):
        while not self._stop.is_set():
            try:
                khz = int(Path(self.freq_path).read_text().strip())
                self.samples.append((time.time(), khz))
            except Exception:
                pass
            time.sleep(0.001)

    def stats(self, start, end, fallback_start=None, fallback_end=None):
        window = [khz for ts, khz in self.samples if start <= ts <= end]
        if not window and fallback_start is not None:
            window = [khz for ts, khz in self.samples if fallback_start <= ts <= fallback_end]
        mhz = [khz / 1000.0 for khz in window]
        if not mhz:
            return (float("nan"), float("nan"), float("nan"), float("nan"), 0)
        return (
            statistics.median(mhz),
            percentile(mhz, 5),
            percentile(mhz, 95),
            min(mhz),
            len(mhz),
        )


def read_freq(path):
    try:
        return Path(path).read_text().strip()
    except Exception:
        return "n/a"


def median(values):
    if not values:
        return float("nan")
    return statistics.median(values)


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_cases(path):
    return {c["id"]: c for c in json.loads(Path(path).read_text())}


def public_api_key(row):
    group_suite = row["group"].split(" / ")[0].split("=", 1)[1]
    return (group_suite, row["case"], row["dtype"], row["threads"], row["shape"])


def ancestor_pids(start_pid=None):
    """Return [pid, ppid, ...] walking /proc/<pid>/stat up to PID 1."""
    cur = os.getpid() if start_pid is None else int(start_pid)
    chain = []
    seen = set()
    while cur > 1 and cur not in seen and len(chain) < 64:
        seen.add(cur)
        chain.append(cur)
        ppid = None
        stat_path = Path(f"/proc/{cur}/stat")
        try:
            text = stat_path.read_text()
            rparen = text.rfind(")")
            if rparen != -1:
                fields = text[rparen + 2:].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
        except Exception:
            pass
        if ppid is None:
            try:
                out = subprocess.check_output(
                    ["ps", "-o", "ppid=", "-p", str(cur)], text=True
                ).strip()
                ppid = int(out) if out else 0
            except Exception:
                break
        if ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return chain


def write_meta(path, fields):
    with open(path, "w") as fh:
        for k, v in fields.items():
            if isinstance(v, (list, tuple)):
                v = ",".join(str(x) for x in v)
            fh.write(f"{k}={v}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--side", required=True, choices=("before", "after"))
    ap.add_argument("--revision", required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--instances-perf", required=True)
    ap.add_argument("--instances-overhead", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--cpus-allowed-list", required=True)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--observer-cpu", type=int, required=True)
    ap.add_argument("--governor", default="n/a")
    ap.add_argument("--boost", default="n/a")
    ap.add_argument("--scaling-max-freq", default="n/a")
    ap.add_argument("--rustc", default="n/a")
    ap.add_argument("--cargo", default="n/a")
    ap.add_argument("--rehearse", action="store_true")
    args = ap.parse_args()

    rows = load_rows(args.rows)
    rows_t = [r for r in rows if int(r["threads"]) == args.threads]
    if not rows_t:
        raise SystemExit(f"no frozen rows for threads={args.threads}")

    # Observer process runs on the observer CPU; children get explicit taskset.
    try:
        os.sched_setaffinity(0, {args.observer_cpu})
    except Exception:
        pass

    out_dir = Path(args.out_root) / f"round-{args.round}" / args.side / f"t{args.threads}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    bin_dir = Path(args.bin_dir)
    binaries = {
        "public_api": bin_dir / "benchmark_cpu_public_api",
        "perf_issue_case": bin_dir / "perf_issue_case",
        "publication_gate": bin_dir / "publication_gate",
        "followup_mwe": bin_dir / "cpu-followup-mwe",
    }
    binary_sha = {}
    for name, path in binaries.items():
        if path.is_file():
            import hashlib
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            binary_sha[name] = h.hexdigest()
        else:
            binary_sha[name] = "MISSING"

    perf_cases = load_cases(args.instances_perf)
    overhead_cases = load_cases(args.instances_overhead)

    freq_cpu = expand_cpu_list(args.pin)[0]
    freq_path = f"/sys/devices/system/cpu/cpu{freq_cpu}/cpufreq/scaling_cur_freq"

    base_env = os.environ.copy()
    # The suite binaries bind their pool width from RAYON_NUM_THREADS.  The
    # other five thread-limit variables stay unset in the parent environment
    # (the binaries set them internally to the same requested width).
    for v in THREAD_VARS:
        base_env.pop(v, None)
    base_env["RAYON_NUM_THREADS"] = str(args.threads)
    parent_thread_env = {
        v: ("SET=" + os.environ[v]) if v in os.environ else "UNSET" for v in THREAD_VARS
    }

    groups = {
        "public_api": [r for r in rows_t if r["suite"] == "cpu/public_api"],
        "cpu_ops": [r for r in rows_t if r["suite"] == "cpu/cpu_ops"],
        "perf_issues": [
            r for r in rows_t
            if r["suite"] == "cpu/perf_issues"
            and perf_cases[r["case"]]["kind"] != "cpu_followup_mwe"
        ],
        "followup": [
            r for r in rows_t
            if r["suite"] == "cpu/perf_issues"
            and perf_cases[r["case"]]["kind"] == "cpu_followup_mwe"
        ],
        "overhead_smoke": [r for r in rows_t if r["suite"] == "cpu/overhead_smoke"],
    }

    out_rows_path = out_dir / f"rows-t{args.threads}-{args.side}-r{args.round}.tsv"
    fieldnames = [
        "row_id", "suite", "case", "op", "dtype", "threads", "shape",
        "side", "round", "order", "value", "value_unit", "value_ms", "status",
        "mhz_median", "mhz_p5", "mhz_p95", "mhz_min", "mhz_samples",
        "host", "nproc", "nproc_all", "cpus_allowed_list", "pin",
        "observer_cpu", "binary_sha256", "error",
    ]

    def row_id(r):
        return "|".join([r["suite"], r["case"], r["dtype"], r["shape"], r["threads"]])

    def base_record(r, group):
        return {
            "row_id": row_id(r),
            "suite": r["suite"],
            "case": r["case"],
            "op": r["op"],
            "dtype": r["dtype"],
            "threads": r["threads"],
            "shape": r["shape"],
            "side": args.side,
            "round": f"round-{args.round}",
            "order": args.order,
            "host": args.host,
            "nproc": args.nproc,
            "nproc_all": args.nproc_all,
            "cpus_allowed_list": args.cpus_allowed_list,
            "pin": args.pin,
            "observer_cpu": args.observer_cpu,
        }

    def freq_fields(stats):
        med, p5, p95, mn, n = stats
        return {
            "mhz_median": f"{med:.1f}" if not math.isnan(med) else "nan",
            "mhz_p5": f"{p5:.1f}" if not math.isnan(p5) else "nan",
            "mhz_p95": f"{p95:.1f}" if not math.isnan(p95) else "nan",
            "mhz_min": f"{mn:.1f}" if not math.isnan(mn) else "nan",
            "mhz_samples": str(n),
        }

    all_records = []
    sampler = FreqSampler(freq_path)
    sampler.start()
    launch_start = time.time()

    def idle_gate(group_name):
        helper = Path(args.harness) / "scripts" / "idle_gate.sh"
        env = os.environ.copy()
        env.pop("BENCHMARK_ALLOW_BUSY_HOST", None)
        env["HARNESS"] = str(Path(args.harness))
        env["BENCHMARK_MEASURED_CPUS"] = args.pin
        env["BENCHMARK_IDLE_WINDOW_SECONDS"] = "3"
        env["BENCHMARK_IDLE_MAX_BUSY"] = "0.05"
        env["BENCHMARK_IDLE_EXCLUDE_PIDS"] = ",".join(str(p) for p in ancestor_pids())
        p = subprocess.run(["bash", str(helper)], env=env, text=True,
                           capture_output=True)
        if p.returncode != 0:
            raise SystemExit(
                f"idle gate failed for {group_name}: {p.stdout}{p.stderr}")
        return (p.stdout + p.stderr).strip()

    def power_check(label):
        if args.rehearse:
            return "rehearsal=1"
        helper = Path(args.harness) / "scripts" / "power_check.sh"
        env = os.environ.copy()
        env["HARNESS"] = str(Path(args.harness))
        p = subprocess.run(["bash", str(helper)], env=env, text=True, capture_output=True)
        if p.returncode != 0:
            raise SystemExit(f"power check failed ({label}): {p.stdout}{p.stderr}")
        return (p.stdout + p.stderr).strip()

    def run_marked_group(group_name, expected_rows, cmd, out_csv, marker_key_fn,
                         csv_parser):
        gate_msg = idle_gate(group_name)
        p_before = power_check(f"{group_name}-before")
        gdir = out_dir / group_name
        gdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "suite_group": group_name,
            "side": args.side,
            "revision": args.revision,
            "threads": args.threads,
            "round": f"round-{args.round}",
            "order": args.order,
            "job": args.job,
            "host": args.host,
            "nproc": args.nproc,
            "nproc_all": args.nproc_all,
            "cpus_allowed_list": args.cpus_allowed_list,
            "measured_cpus": args.pin,
            "observer_cpu": args.observer_cpu,
            "governor": args.governor,
            "boost": args.boost,
            "scaling_max_freq": args.scaling_max_freq,
            "rustc": args.rustc,
            "cargo": args.cargo,
            "command": " ".join(["taskset", "-c", args.pin] + cmd),
            "binary_sha256": binary_sha.get(
                "public_api" if group_name == "public_api" else "publication_gate", "MISSING"),
            "idle_gate": gate_msg,
            "power_before": p_before,
            "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        for k, v in parent_thread_env.items():
            meta[k] = v
        write_meta(gdir / "meta.txt", meta)

        stderr_path = gdir / "stderr.log"
        stdout_log = gdir / "stdout.log"
        markers = {}
        proc_start = time.time()
        if out_csv.exists():
            out_csv.unlink()
        with open(stderr_path, "w") as err_fh, open(stdout_log, "w") as out_fh:
            proc = subprocess.Popen(
                ["taskset", "-c", args.pin] + cmd,
                env=base_env, stdout=out_fh, stderr=subprocess.PIPE,
                text=True, bufsize=1,
            )
            assert proc.stderr is not None
            for line in proc.stderr:
                ts = time.time()
                line = line.rstrip("\n")
                err_fh.write(f"{ts:.6f}\t{line}\n")
                err_fh.flush()
                if line.startswith("T14_BEGIN\t") or line.startswith("T14_END\t"):
                    parts = line.split("\t")
                    kind = parts[0]
                    key = marker_key_fn(tuple(parts[1:]))
                    if kind == "T14_BEGIN":
                        markers.setdefault(key, {})["start"] = ts
                    else:
                        markers.setdefault(key, {})["end"] = ts
                elif line.startswith("T14_"):
                    err_fh.write("unparsed marker\n")
            proc.wait()
        proc_end = time.time()
        if proc.returncode != 0:
            raise SystemExit(f"{group_name} binary exited {proc.returncode} (see {stderr_path})")
        parse_path = stdout_log if group_name == "cpu_ops" else out_csv
        csv_rows = csv_parser(parse_path)
        # Expected rows may include several thread counts in the CSV; match on this T.
        by_key = {}
        for cr in csv_rows:
            by_key.setdefault(cr["_key"], cr)
        for r in expected_rows:
            rec = base_record(r, group_name)
            rec["binary_sha256"] = meta["binary_sha256"]
            key = expected_key_fn(group_name, r)
            cr = by_key.get(key)
            if cr is None:
                rec.update({
                    "value": "", "value_unit": "", "value_ms": "", "status": "missing",
                    "error": "row not present in binary output",
                })
                rec.update(freq_fields((float("nan"),) * 4 + (0,)))
                all_records.append(rec)
                continue
            m = markers.get(key)
            if m and "start" in m and "end" in m:
                stats = sampler.stats(m["start"], m["end"], proc_start, proc_end)
            else:
                stats = sampler.stats(proc_start, proc_end)
            rec.update(freq_fields(stats))
            rec["status"] = cr.get("status", "failed")
            rec["error"] = cr.get("error", "")
            rec["value"] = cr.get("value", "")
            rec["value_unit"] = cr.get("unit", "")
            rec["value_ms"] = cr.get("value_ms", "")
            all_records.append(rec)
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta["power_after"] = power_check(f"{group_name}-after")
        meta["wall_s"] = f"{proc_end - proc_start:.3f}"
        write_meta(gdir / "meta.txt", meta)

    def expected_key_fn(group_name, r):
        if group_name == "public_api":
            return public_api_key(r)
        if group_name == "cpu_ops":
            return (r["case"], r["dtype"], r["threads"], r["shape"])
        return (r["case"], r["dtype"], r["threads"])

    def parse_public_api_csv(path):
        out = []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["suite"], row["benchmark"], row["dtype"],
                       row["threads"], row["shape"])
                status = row.get("status", "")
                value_ms = ""
                if status == "ok":
                    value_ms = row.get("median_ms", "")
                out.append({
                    "_key": key,
                    "status": status,
                    "value": row.get("median_ms", ""),
                    "unit": "ms",
                    "value_ms": value_ms,
                    "error": "" if status == "ok" else row.get("notes", status),
                })
        return out

    def parse_publication_gate_csv(path):
        out = []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("phase") not in ("", "primal"):
                    continue
                key = (row["op"], row["dtype"], row["shape"])
                status = row.get("status", "")
                value_ms = row.get("median_ms", "") if status == "ok" else ""
                out.append({
                    "_key": key,
                    "status": status,
                    "value": row.get("median_ms", ""),
                    "unit": "ms",
                    "value_ms": value_ms,
                    "error": "" if status == "ok" else status,
                })
        return out

    def pub_marker_key(fields):
        # suite, benchmark, dtype, threads, shape
        return tuple(fields[:5])

    def gate_marker_key(fields):
        # suite, op, dtype, shape -> our expected key is (op,dtype,threads,shape)
        suite, op, dtype, shape = fields[:4]
        return (op, dtype, str(args.threads), shape)

    def gate_csv_key_wrapper(rows):
        # publication_gate CSV has no threads column; put current T in key.
        out = []
        for r in rows:
            r["_key"] = (r["_key"][0], r["_key"][1], str(args.threads), r["_key"][2])
            out.append(r)
        return out

    # ---------------- groups ----------------
    if groups["public_api"]:
        names = sorted(set(r["case"] for r in groups["public_api"]))
        env = base_env.copy()
        env["PUBLIC_API_EXECUTION_FILTER"] = "direct"
        env["PUBLIC_API_BENCHMARK_FILTER"] = ",".join(names)
        env["BENCH_RUNS"] = "7"
        env["BENCH_WARMUPS"] = "3"
        # run_marked_group uses base_env; temporarily swap it
        old_env = base_env
        base_env = env
        out_csv = out_dir / "public_api.csv"
        run_marked_group(
            "public_api", groups["public_api"],
            [str(binaries["public_api"]), "--num-threads", str(args.threads),
             "--output", str(out_csv)],
            out_csv, pub_marker_key, parse_public_api_csv,
        )
        base_env = old_env

    if groups["cpu_ops"]:
        env = base_env.copy()
        env["PUBLICATION_GATE_PROFILE"] = "full"
        env["PUBLICATION_GATE_SUITE"] = "all"
        env["PUBLICATION_GATE_TENFERRO_MODE"] = "eager"
        env["CPU_OPS_BENCHMARK_FILTER"] = "matmul,qr,eigh,solve,svd"
        env["BENCH_RUNS"] = "7"
        env["BENCH_WARMUPS"] = "3"
        old_env = base_env
        base_env = env
        out_csv = out_dir / "cpu_ops.csv"
        def parser(path):
            return gate_csv_key_wrapper(parse_publication_gate_csv(path))
        run_marked_group(
            "cpu_ops", groups["cpu_ops"],
            [str(binaries["publication_gate"])],
            out_csv, gate_marker_key, parser,
        )
        base_env = old_env

    def run_single_case_group(group_name, expected_rows, runner):
        gate_msg = idle_gate(group_name)
        p_before = power_check(f"{group_name}-before")
        gdir = out_dir / group_name
        gdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "suite_group": group_name,
            "side": args.side,
            "revision": args.revision,
            "threads": args.threads,
            "round": f"round-{args.round}",
            "order": args.order,
            "job": args.job,
            "host": args.host,
            "nproc": args.nproc,
            "nproc_all": args.nproc_all,
            "cpus_allowed_list": args.cpus_allowed_list,
            "measured_cpus": args.pin,
            "observer_cpu": args.observer_cpu,
            "governor": args.governor,
            "boost": args.boost,
            "scaling_max_freq": args.scaling_max_freq,
            "rustc": args.rustc,
            "cargo": args.cargo,
            "idle_gate": gate_msg,
            "power_before": p_before,
            "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        for k, v in parent_thread_env.items():
            meta[k] = v
        write_meta(gdir / "meta.txt", meta)
        group_start = time.time()
        for r in expected_rows:
            rec = base_record(r, group_name)
            rec.update({
                "value": "", "value_unit": "ns/op", "value_ms": "",
                "status": "missing", "error": "",
                "mhz_median": "nan", "mhz_p5": "nan", "mhz_p95": "nan",
                "mhz_min": "nan", "mhz_samples": "0",
            })
            try:
                info = runner(r, gdir)
            except Exception as exc:
                rec["status"] = "failed"
                rec["error"] = str(exc)
                all_records.append(rec)
                continue
            start, end = info["start"], info["end"]
            stats = sampler.stats(start, end, group_start, time.time())
            rec.update(freq_fields(stats))
            rec["binary_sha256"] = info.get("binary_sha256", "MISSING")
            rec["status"] = info.get("status", "failed")
            rec["error"] = info.get("error", "")
            if rec["status"] == "ok":
                vals = info["values"]
                med = median(vals)
                rec["value"] = f"{med:.3f}"
                rec["value_ms"] = f"{med / 1e6:.9f}"
            all_records.append(rec)
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta["power_after"] = power_check(f"{group_name}-after")
        meta["wall_s"] = f"{time.time() - group_start:.3f}"
        write_meta(gdir / "meta.txt", meta)

    def run_json_binary(cmd, env, gdir, log_name, check_passed):
        log_path = gdir / log_name
        start = time.time()
        p = subprocess.run(
            ["taskset", "-c", args.pin] + cmd, env=env,
            text=True, capture_output=True,
        )
        end = time.time()
        log_path.write_text(f"rc={p.returncode}\nstart={start:.6f}\nend={end:.6f}\n--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}\n")
        if p.returncode != 0:
            raise RuntimeError(f"rc={p.returncode}: {p.stderr.strip()[:500]}")
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("no stdout JSON")
        row = json.loads(lines[-1])
        status = row.get("correctness_status", "")
        if check_passed and status not in ("passed", "ok"):
            raise RuntimeError(f"status={status}: {row.get('error', '')}")
        samples = row.get("samples") or []
        values = []
        for s in samples:
            it = s.get("iterations", 0)
            if it:
                values.append(float(s.get("elapsed_ns", 0)) / float(it))
        if not values:
            raise RuntimeError(f"no samples (status={status}, error={row.get('error', '')})")
        return {
            "start": start, "end": end, "values": values,
            "status": "ok", "error": "",
            "binary_sha256": binary_sha.get(
                "perf_issue_case" if "perf_issue_case" in cmd[0] else "followup_mwe", "MISSING"),
        }

    def perf_runner(r, gdir):
        case = perf_cases[r["case"]]
        env = base_env.copy()
        cmd = [
            str(binaries["perf_issue_case"]),
            "--case", r["case"],
            "--params", json.dumps(case["params"]),
            "--threads", str(args.threads),
            "--warmups", "3",
            "--samples", "15",
            "--target-ns", "2000000",
        ]
        return run_json_binary(cmd, env, gdir, f"perf-{r['case']}.log", True)

    def followup_runner(r, gdir):
        case = perf_cases[r["case"]]
        p = case.get("followup_mwe", case["params"])
        cid = p["case_id"]
        path = p.get("path", case.get("arm", p.get("rust_path", "direct-shared")))
        env = base_env.copy()
        env["CPU_FOLLOWUP_TARGET_NS"] = "2000000"
        cmd = [
            str(binaries["followup_mwe"]),
            cid, path, str(args.threads), "15",
        ]
        return run_json_binary(cmd, env, gdir, f"followup-{r['case']}.log", False)

    def overhead_runner(r, gdir):
        case = overhead_cases[r["case"]]
        env = base_env.copy()
        cmd = [
            str(binaries["perf_issue_case"]),
            "--case", r["case"],
            "--params", json.dumps(case["params"]),
            "--threads", str(args.threads),
            "--warmups", "3",
            "--samples", "15",
            "--target-ns", "2000000",
        ]
        return run_json_binary(cmd, env, gdir, f"overhead-{r['case']}.log", True)

    if groups["perf_issues"]:
        run_single_case_group("perf_issues", groups["perf_issues"], perf_runner)
    if groups["followup"]:
        run_single_case_group("followup", groups["followup"], followup_runner)
    if groups["overhead_smoke"]:
        run_single_case_group("overhead_smoke", groups["overhead_smoke"], overhead_runner)

    sampler.stop()

    with open(out_rows_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for rec in all_records:
            w.writerow({k: rec.get(k, "") for k in fieldnames})

    missing = sum(1 for r in all_records if r.get("status") != "ok")
    print(
        f"CELL_DONE side={args.side} round={args.round} threads={args.threads} "
        f"rows={len(all_records)} ok={len(all_records)-missing} non_ok={missing} "
        f"wall_s={time.time()-launch_start:.1f} out={out_rows_path}"
    )
    if len(all_records) != len(rows_t):
        raise SystemExit(f"expected {len(rows_t)} rows, wrote {len(all_records)}")


if __name__ == "__main__":
    main()

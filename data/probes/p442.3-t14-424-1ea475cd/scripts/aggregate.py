#!/usr/bin/env python3
"""Aggregate >=5 launches of one T14 harness suite.

Reads results/launches/<suite>/launch-N/rows.tsv, takes the median over the
launches of every row metric (and median/min of the per-row MHz), recomputes
gate/verdict from the median, and writes:
  results/<suite>.log             aggregated SUMMARY lines (harvest.py input)
  results/meta/<suite>.meta.txt   combined per-launch meta
  results/launches/<suite>/summary.tsv
"""
import argparse
import os
import pathlib
import re
import statistics


def fields_of(text):
    return dict(re.findall(r"(\w+)=([^\s]+)", text))


def load_launches(results, suite, n_launches):
    launches = []
    for i in range(1, n_launches + 1):
        path = results / "launches" / suite / f"launch-{i}" / "rows.tsv"
        if not path.exists():
            raise SystemExit(f"ERROR: missing {path}")
        rows = {}
        order = []
        with open(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                rec = dict(zip(header, parts))
                rows[rec["row_key"]] = rec
                order.append(rec["row_key"])
        launches.append((order, rows))
    return launches


def med(vals):
    return statistics.median(vals)


def fmt(v, digits=2):
    return f"{v:.{digits}f}"


def parse_common(suite, line):
    rest = line[len("SUMMARY "):]
    f = fields_of(rest)
    if suite == "fft":
        n = re.match(r"^length=(\d+)\b", rest).group(1)
        return f"length={n}", {"length": n}, f
    if suite == "ops":
        m = re.match(r"^case=(\w+) length=(\d+)\b", rest)
        return f"case={m.group(1)} length={m.group(2)}", {"case": m.group(1), "length": m.group(2)}, f
    if suite == "linalg":
        ident = rest.split(" calls=")[0]
        return ident, {}, f
    if suite == "contraction":
        if rest.startswith("shape="):
            m = re.match(r"^(shape=\S+ bare=\S+)\b", rest)
            f2 = fields_of(rest)
            return m.group(1), {"shape": f2["shape"], "bare": f2["bare"]}, f2
        ident = rest.split(" reps=")[0]
        return ident, {}, f
    raise SystemExit(f"ERROR: unknown suite {suite}")


def aggregate_suite(results, suite, n_launches):
    launches = load_launches(results, suite, n_launches)
    keys = launches[0][0]
    for idx, (order, rows) in enumerate(launches, 1):
        missing = [k for k in keys if k not in rows]
        extra = [k for k in rows if k not in keys]
        if missing or extra:
            raise SystemExit(
                f"ERROR: {suite} launch-{idx} row set differs: missing={missing[:5]} extra={extra[:5]}")

    out_lines = []
    summary_rows = []
    for key in keys:
        recs = [rows[key] for _, rows in launches]
        parsed = [parse_common(suite, r["summary"]) for r in recs]
        ident, id_fields, f0 = parsed[0]
        # All launches must describe the same row identity.
        for other_ident, _, _ in parsed[1:]:
            if other_ident != ident:
                raise SystemExit(f"ERROR: {suite} row identity mismatch {ident!r} vs {other_ident!r}")
        fs = [p[2] for p in parsed]
        mhz_med = med([float(r["mhz_median"]) for r in recs])
        mhz_min = min(float(r["mhz_min"]) for r in recs)
        valid = all(f.get("valid") == "true" for f in fs)

        def mnum(name, digits=2):
            vals = [float(f[name]) for f in fs]
            return fmt(med(vals), digits)

        def mint(name):
            vals = [float(f[name]) for f in fs]
            return str(int(round(med(vals))))

        if suite == "fft":
            n = int(id_fields["length"])
            reps = f0.get("reps", "0")
            if n == 4:
                gate = "INVALID" if not valid else ("PASS" if float(mnum("diff_median_ns", 2)) <= 60.0 else "FAIL")
            else:
                gate = "REPORT"
            line = (
                f"SUMMARY length={n} reps={reps} blocks=30 "
                f"ours_median_ns={mnum('ours_median_ns')} bare_median_ns={mnum('bare_median_ns')} "
                f"diff_median_ns={mnum('diff_median_ns')} constant_median_ns={mnum('constant_median_ns')} "
                f"constant_diff_median_ns={mnum('constant_diff_median_ns')} "
                f"aa_median_abs_ns={mnum('aa_median_abs_ns')} aa_limit_ns={mnum('aa_limit_ns')} "
                f"valid={'true' if valid else 'false'} "
                f"ours_alloc_per_call={mnum('ours_alloc_per_call')} "
                f"bare_alloc_per_call={mnum('bare_alloc_per_call')} "
                f"constant_alloc_per_call={mnum('constant_alloc_per_call')} "
                f"gate={gate} launches={n_launches} mhz_median={fmt(mhz_med, 1)} mhz_min={fmt(mhz_min, 1)}"
            )
            verdict = gate
        elif suite == "ops":
            case = id_fields["case"]
            n = int(id_fields["length"])
            reps = f0.get("reps", "0")
            if case == "neg_vs_strided" and n == 4:
                gate = "INVALID" if not valid else ("PASS" if float(mnum("diff_median_ns", 2)) <= 60.0 else "FAIL")
            else:
                gate = "REPORT"
            line = (
                f"SUMMARY case={case} length={n} reps={reps} blocks=30 "
                f"ours_median_ns={mnum('ours_median_ns')} bare_median_ns={mnum('bare_median_ns')} "
                f"diff_median_ns={mnum('diff_median_ns')} "
                f"aa_median_abs_ns={mnum('aa_median_abs_ns')} aa_limit_ns={mnum('aa_limit_ns')} "
                f"valid={'true' if valid else 'false'} "
                f"ours_alloc_per_call={mnum('ours_alloc_per_call')} "
                f"bare_alloc_per_call={mnum('bare_alloc_per_call')} "
                f"gate={gate} launches={n_launches} mhz_median={fmt(mhz_med, 1)} mhz_min={fmt(mhz_min, 1)}"
            )
            verdict = gate
        elif suite == "linalg":
            limit_str = f0.get("limit", "None")
            lim = None
            m = re.match(r"^Some\(([-0-9.eE+]+)\)$", limit_str)
            if m:
                lim = float(m.group(1))
            verdicts = [f.get("verdict", "REPORT") for f in fs]
            if all(v == "REPORT" for v in verdicts):
                verdict = "REPORT"
            elif not valid:
                verdict = "INVALID"
            elif lim is not None:
                verdict = "PASS" if float(mnum("difference", 1)) <= lim else "FAIL"
            else:
                verdict = "REPORT"
            line = (
                f"SUMMARY {ident} calls={mint('calls')} ours={mnum('ours', 1)} bare={mnum('bare', 1)} "
                f"difference={mnum('difference', 1)} control={mnum('control', 1)} "
                f"valid={'true' if valid else 'false'} allocations={mint('allocations')} "
                f"bare_allocations={mint('bare_allocations')} limit={limit_str} verdict={verdict} "
                f"launches={n_launches} mhz_median={fmt(mhz_med, 1)} mhz_min={fmt(mhz_min, 1)}"
            )
            gate = verdict
        else:  # contraction
            if "shape" in id_fields:
                shape = id_fields["shape"]
                bare = id_fields["bare"]
                reps = f0.get("reps", "0")
                if shape == "2x2" and bare == "plan":
                    gate = "INVALID" if not valid else ("PASS" if float(mnum("diff_median_ns", 2)) <= 60.0 else "FAIL")
                else:
                    gate = "REPORT"
                line = (
                    f"SUMMARY shape={shape} bare={bare} reps={reps} blocks=30 "
                    f"ours_median_ns={mnum('ours_median_ns')} bare_median_ns={mnum('bare_median_ns')} "
                    f"diff_median_ns={mnum('diff_median_ns')} "
                    f"aa_median_abs_ns={mnum('aa_median_abs_ns')} aa_limit_ns={mnum('aa_limit_ns')} "
                    f"valid={'true' if valid else 'false'} "
                    f"ours_alloc_per_call={mnum('ours_alloc_per_call')} "
                    f"bare_alloc_per_call={mnum('bare_alloc_per_call')} "
                    f"gate={gate} launches={n_launches} mhz_median={fmt(mhz_med, 1)} mhz_min={fmt(mhz_min, 1)}"
                )
            else:
                reps = f0.get("reps", "0")
                gate = "REPORT"
                line = (
                    f"SUMMARY {ident} reps={reps} blocks=30 "
                    f"ours_median_ns={mnum('ours_median_ns')} bare_median_ns={mnum('bare_median_ns')} "
                    f"diff_median_ns={mnum('diff_median_ns')} "
                    f"aa_median_abs_ns={mnum('aa_median_abs_ns')} aa_limit_ns={mnum('aa_limit_ns')} "
                    f"valid={'true' if valid else 'false'} "
                    f"ours_alloc_per_call={mnum('ours_alloc_per_call')} "
                    f"bare_alloc_per_call={mnum('bare_alloc_per_call')} "
                    f"gate={gate} launches={n_launches} mhz_median={fmt(mhz_med, 1)} mhz_min={fmt(mhz_min, 1)}"
                )
            verdict = gate
        out_lines.append(line)
        summary_rows.append((key, n_launches, fmt(mhz_med, 1), fmt(mhz_min, 1), verdict, line))

    log_path = results / f"{suite}.log"
    with open(log_path, "w") as fh:
        fh.write("\n".join(out_lines) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    meta_dir = results / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    launch1 = meta_dir / f"{suite}.launch-1.meta.txt"
    text = launch1.read_text() if launch1.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    text += f"launches={n_launches}\n"
    text += "launch_meta=" + ",".join(
        f"results/meta/{suite}.launch-{i}.meta.txt" for i in range(1, n_launches + 1)) + "\n"
    text += "aggregate=median_over_launches\n"
    meta_path = meta_dir / f"{suite}.meta.txt"
    meta_path.write_text(text)

    summary_path = results / "launches" / suite / "summary.tsv"
    with open(summary_path, "w") as fh:
        fh.write("row_key\tlaunches\tmhz_median\tmhz_min\tgate_or_verdict\tsummary\n")
        for key, nl, mm, mn, v, line in summary_rows:
            fh.write(f"{key}\t{nl}\t{mm}\t{mn}\t{v}\t{line}\n")
        fh.flush()
        os.fsync(fh.fileno())

    gates = sum(1 for r in summary_rows if r[4] in ("PASS", "FAIL", "INVALID"))
    print(f"AGG_OK suite={suite} rows={len(summary_rows)} gate_rows={gates} launches={n_launches}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--suite", required=True, choices=("fft", "ops", "linalg", "contraction"))
    p.add_argument("--launches", type=int, required=True)
    a = p.parse_args()
    aggregate_suite(pathlib.Path(a.results), a.suite, a.launches)


if __name__ == "__main__":
    main()

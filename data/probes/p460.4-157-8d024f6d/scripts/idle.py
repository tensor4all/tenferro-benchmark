#!/usr/bin/env python3
"""Quiet-host gate: every CPU's busy fraction over a window must be <= max_busy."""
import sys
import time

window = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
max_busy = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05


def read():
    d = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("cpu") and line[3:4].isdigit():
                p = line.split()
                cpu = int(p[0][3:])
                vals = list(map(int, p[1:]))
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                d[cpu] = (total, idle)
    return d


a = read()
time.sleep(window)
b = read()
worst = 0.0
for cpu in sorted(set(a) & set(b)):
    dt = b[cpu][0] - a[cpu][0]
    di = b[cpu][1] - a[cpu][1]
    busy = 1.0 - di / dt if dt > 0 else 0.0
    worst = max(worst, busy)
    print(f"cpu{cpu} busy={busy:.3f}")
print(
    f"idle gate: window={window}s max_busy={max_busy} worst={worst:.3f} "
    f"{'ok' if worst <= max_busy else 'FAIL'}"
)
sys.exit(0 if worst <= max_busy else 1)

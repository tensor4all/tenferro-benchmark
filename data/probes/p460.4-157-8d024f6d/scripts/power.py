#!/usr/bin/env python3
"""Record and check the class-A power state (boost off, performance governor)."""
import glob
import os
import sys

label = sys.argv[1] if len(sys.argv) > 1 else ""
online = "?"
try:
    online = open("/sys/devices/system/cpu/online").read().strip()
except OSError:
    pass

boost = None
for p in (
    "/sys/devices/system/cpu/cpufreq/boost",
    "/sys/devices/system/cpu/cpu0/cpufreq/boost",
):
    if os.path.exists(p):
        try:
            boost = open(p).read().strip()
        except OSError:
            pass
        break
if boost is None:
    vals = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/boost")):
        try:
            vals.append(open(p).read().strip())
        except OSError:
            pass
    if vals:
        boost = vals[0]

govs = {}
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")):
    try:
        govs[p] = open(p).read().strip()
    except OSError:
        pass
govset = sorted(set(govs.values()))

maxfreqs = []
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq")):
    try:
        maxfreqs.append(int(open(p).read().strip()))
    except OSError:
        pass

ok = True
if boost is not None and boost != "0":
    ok = False
if govset and govset != ["performance"]:
    ok = False

freq = "na"
if maxfreqs:
    freq = f"{min(maxfreqs)}-{max(maxfreqs)}"
print(
    f"power check ({label}): {'ok' if ok else 'FAIL'} online={online} "
    f"boost={boost if boost is not None else 'unavailable'} "
    f"governors={govset} maxfreq_khz={freq} ncpu={len(govs)}"
)
sys.exit(0 if ok else 1)

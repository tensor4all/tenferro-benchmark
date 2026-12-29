"""High-rate active MHz sampler for the short CPU overhead gate run.

Writes one line per sample: epoch seconds followed by scaling_cur_freq (kHz) of
cpu0..cpu7. Pinned to core 15 by the caller (outside the measured cpu0).
"""
import time

FILES = [f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq" for i in range(8)]

while True:
    t = time.time()
    vals = []
    for path in FILES:
        with open(path) as fh:
            vals.append(fh.read().strip())
    print(f"{t:.6f} " + " ".join(vals), flush=True)
    time.sleep(0.0005)

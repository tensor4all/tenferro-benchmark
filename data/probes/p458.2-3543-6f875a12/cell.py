#!/usr/bin/env python3
import csv
import hashlib
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

SYS = Path('/sys/devices/system/cpu')
PROC = Path('/proc')


def cpulist(text):
    for part in text.strip().split(','):
        ends = part.split('-')
        yield from range(int(ends[0]), int(ends[-1]) + 1)


def mask(cpus):
    return ','.join(map(str, sorted(cpus)))


def stat(pid):
    return (PROC / str(pid) / 'stat').read_text().rsplit(') ', 1)[1].split()


def idle(cpus):
    exempt = {os.getpid()}
    parent = os.getppid()
    while parent and parent not in exempt:
        exempt.add(parent)
        parent = int(stat(parent)[1])
    for path in PROC.glob('[0-9]*/comm'):
        try:
            pid = int(path.parent.name)
            if pid not in exempt and re.match(r'cargo|rustc|clang|cc1|cmake|benchmark_|softmax_row', path.read_text()):
                if os.sched_getaffinity(pid) & cpus:
                    raise RuntimeError(f'competing process: {pid} {path.read_text().strip()}')
        except (FileNotFoundError, ProcessLookupError):
            continue

    def snapshot():
        rows = {}
        for line in (PROC / 'stat').read_text().splitlines():
            label, *values = line.split()
            if label.startswith('cpu') and label[3:].isdigit() and int(label[3:]) in cpus:
                ticks = list(map(int, values[:8]))
                rows[label] = sum(ticks), ticks[3] + ticks[4]
        return rows

    before = snapshot()
    time.sleep(2)
    after = snapshot()
    for cpu, (total, idle_ticks) in before.items():
        t, i = after[cpu]
        if t <= total or 1 - (i - idle_ticks) / (t - total) > .05:
            raise RuntimeError(f'idle gate rejected {cpu}: total={t-total} idle={i-idle_ticks}')


def power(cpus, rehearse):
    def read(path):
        return path.read_text().strip() if path.exists() else 'unknown'

    boost = read(SYS / 'cpufreq/boost')
    if boost == 'unknown':
        boost = read(SYS / f'cpu{min(cpus)}/cpufreq/boost')
    paths = [SYS / f'cpu{cpu}/cpufreq' for cpu in sorted(cpus)]
    gov = ';'.join(read(p / 'scaling_governor') for p in paths)
    cap = ';'.join(read(p / 'scaling_max_freq') for p in paths)
    mhz = ';'.join(str(float(khz)/1000) if khz != 'unknown' else khz
                   for khz in (read(p / 'scaling_cur_freq') for p in paths))
    if not rehearse and (boost != '0' or set(gov.split(';')) != {'performance'}
                         or set(cap.split(';')) != {'3000000'} or 'unknown' in mhz):
        raise RuntimeError(f'not class A: {boost=} {gov=} {cap=} {mhz=}')
    return boost, gov, cap, mhz


def main():
    kind, width, *flags = sys.argv[1:]
    threads = int(width)
    rehearse = flags == ['--rehearse']
    dry = flags == ['--dry']
    assert kind in ('short', 'large') and threads in (1, 4, 8) and (not flags or rehearse or dry)
    allowed = os.sched_getaffinity(0)
    domains = sorted({tuple(cpulist((SYS / f'cpu{cpu}/cache/index3/shared_cpu_list').read_text()))
                      for cpu in allowed})
    domain = next(set(d) for d in domains if len(set(d) & allowed) >= threads and allowed - set(d))
    cpus = set(sorted(domain & allowed)[:threads])
    observer = allowed - domain
    os.sched_setaffinity(0, observer)
    print(f'{kind=} {threads=} measured={mask(cpus)} observer={mask(observer)}', flush=True)
    folder = Path('rehearsal' if rehearse or dry else 'cells')
    folder.mkdir(exist_ok=True)
    with (folder / f'{kind}-t{threads}.csv').open('x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow('form,shape,axis,mode,sample,batch_ops,ns,kind,threads,round,arm,host,job,measured,observer,boost,governor,cap_khz,mhz_before,mhz_after,sha256'.split(','))
        for round_id, pair in enumerate(('B',) if dry else ('BA',) if rehearse else ('BA', 'AB', 'BA', 'AB', 'BA'), 1):
            for phase in pair:
                arm = {'A': 'before', 'B': 'after'}[phase]
                binary = Path(f'bin/{arm}')
                with binary.open('rb') as stream:
                    sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                idle(domain)
                boost, gov, cap, mhz_before = power(cpus, rehearse)
                print(f'launch round={round_id} arm={arm}', flush=True)
                args = ['taskset', '-c', mask(cpus), str(binary), width, kind]
                result = subprocess.check_output(args + (['--dry'] if dry else []), text=True)
                boost_after, gov_after, cap_after, mhz_after = power(cpus, rehearse)
                if not rehearse and (boost, gov, cap) != (boost_after, gov_after, cap_after):
                    raise RuntimeError('power state changed mid-launch')
                for row in csv.reader(result.splitlines()):
                    writer.writerow([*row, kind, threads, round_id, arm, socket.gethostname(),
                                     os.getenv('SLURM_JOB_ID', 'manual'), mask(cpus), mask(observer),
                                     boost, gov, cap, mhz_before, mhz_after, sha])
                out.flush()
                os.fsync(out.fileno())


if __name__ == '__main__':
    main()

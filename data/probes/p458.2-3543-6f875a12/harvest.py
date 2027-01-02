#!/usr/bin/env python3
"""Run in a local copy of the probe with evo2 cells/ and jobs.tsv."""
import csv
from itertools import product
import math
from pathlib import Path
from statistics import median
import sys

forms = ('log_softmax', 'masked_softmax', 'masked_log_softmax')
modes = ('eager_forward', 'traced_forward', 'traced_forward_backward')
summary = []
for kind, threads in product(('short', 'large'), (1, 4, 8)):
    shape = {'short': '16x16', 'large': '1024x1024'}[kind]
    keys = set(product(forms, (shape,), ('0', '1'), modes))
    if kind == 'short':
        keys.update(product(forms, ('8x4096',), ('0',), modes[:1]))
    file = Path(f'cells/{kind}-t{threads}.csv')
    data = {}
    with file.open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ('form', 'shape', 'axis', 'mode'))
            index = (key, row['arm'], int(row['round']), int(row['sample']))
            ns = float(row['ns'])
            if (index in data or row['kind'] != kind or row['threads'] != str(threads)
                    or not math.isfinite(ns) or ns <= 0):
                sys.exit(f'invalid row in {file}: {row}')
            data[index] = ns
    arms = ('before', 'after')
    rounds = range(1, 6)
    samples = range(15)
    if set(data) != set(product(keys, arms, rounds, samples)):
        sys.exit(f'incomplete/unexpected rows in {file}')
    for key in sorted(keys):
        before, after = [median(median(data[key, arm, r, s] for s in samples)
                                for r in rounds) for arm in arms]
        summary.append((*key, kind, threads, before, after, after/before, after/before > 1.03))
with open('summary.csv', 'w', newline='') as out:
    writer = csv.writer(out)
    writer.writerow('form,shape,axis,mode,kind,threads,before_ns,after_ns,after_over_before,over_3_percent'.split(','))
    writer.writerows(summary)
failures = sum(row[-1] for row in summary)
print(f'{len(summary)} comparisons; {failures} exceed 3% slowdown')
sys.exit(bool(failures))

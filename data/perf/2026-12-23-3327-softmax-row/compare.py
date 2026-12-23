"""compare.py <this dir>: results/<side>-t<N>-<job>/rows.tsv -> comparison.tsv and a summary.

Ratios are fix / main of the per-case median.
"""

import csv
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
cells = {}
for path in sorted(root.glob("results/*/rows.tsv")):
    side, t = path.parent.name.split("-")[:2]
    with path.open() as fh:
        cells[side, t[1:]] = {
            r["id"].split("/", 2)[2]: r for r in csv.DictReader(fh, delimiter="\t")
        }

out = ["revision_fix\tthreads\tcase\tfix_median_ns\tfix_iqr_ns\tmain_median_ns\tmain_iqr_ns\tfix_over_main"]
for t in ("1", "8"):
    if ("fix", t) not in cells or ("main", t) not in cells:
        continue
    fix, main = cells["fix", t], cells["main", t]
    assert fix.keys() == main.keys()
    ratios = {}
    for case in sorted(fix):
        a, b = fix[case], main[case]
        ratios[case] = float(a["median_ns"]) / float(b["median_ns"])
        out.append(
            "\t".join(
                [a["revision"], t, case, a["median_ns"], a["iqr_ns"], b["median_ns"], b["iqr_ns"], f"{ratios[case]:.3f}"]
            )
        )
    geo = math.exp(sum(map(math.log, ratios.values())) / len(ratios))
    above = {c: r for c, r in ratios.items() if r > 1.05}
    print(f"threads={t} cases={len(ratios)} geomean_fix_over_main={geo:.3f} above_1.05={len(above)}")
    for case, r in sorted(above.items(), key=lambda kv: -kv[1]):
        a, b = fix[case], main[case]
        print(f"  {case} main={b['median_ns']} ({b['iqr_ns']}) fix={a['median_ns']} ({a['iqr_ns']}) ratio={r:.3f}")
(root / "comparison.tsv").write_text("\n".join(out) + "\n")

PR #3509 FFT cpu_overhead_gate (evo2)
BEFORE (pr_base): 852e153543f4d67661506349fbd751490773650c
AFTER  (pr_head): 5feb2a65dc722546d0a9ab1a729637d2b41672d3
suite sha256: a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813

| side | role | round | n | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| BEFORE | pr_base | 1 | 4 | 10515 | 85.80 | 21.52 | 64.27 | 0.34 (5.00) | true | 0.00/1.00 | 2977.5/2974.2 | FAIL |
| BEFORE | pr_base | 1 | 64 | 10515 | 153.33 | 98.10 | 55.60 | 0.50 (9.81) | true | 0.00/1.00 | 2980.9/2975.9 | REPORT |
| BEFORE | pr_base | 1 | 1024 | 10515 | 2056.95 | 2043.95 | 16.50 | 7.00 (204.40) | true | 0.00/1.00 | 2982.4/2971.3 | REPORT |
| AFTER | pr_head | 1 | 4 | 10515 | 73.11 | 21.52 | 51.52 | 0.34 (5.00) | true | 0.00/1.00 | 2972.5/2966.1 | PASS |
| AFTER | pr_head | 1 | 64 | 10515 | 141.86 | 96.76 | 44.57 | 0.33 (9.68) | true | 0.00/1.00 | 2981.3/2977.9 | REPORT |
| AFTER | pr_head | 1 | 1024 | 10515 | 2028.45 | 2033.40 | -3.00 | 9.05 (203.34) | true | 0.00/1.00 | 2982.7/2982.0 | REPORT |
| BEFORE | pr_base | 2 | 4 | 10515 | 85.28 | 21.50 | 63.74 | 0.34 (5.00) | true | 0.00/1.00 | 2978.8/2977.7 | FAIL |
| BEFORE | pr_base | 2 | 64 | 10515 | 155.30 | 97.76 | 58.03 | 0.30 (9.78) | true | 0.00/1.00 | 2980.1/2979.3 | REPORT |
| BEFORE | pr_base | 2 | 1024 | 10515 | 2039.95 | 2098.45 | -58.00 | 2.05 (209.84) | true | 0.00/1.00 | 2982.7/2981.5 | REPORT |
| AFTER | pr_head | 2 | 4 | 10515 | 74.42 | 21.50 | 52.92 | 0.34 (5.00) | true | 0.00/1.00 | 2979.1/2977.4 | PASS |
| AFTER | pr_head | 2 | 64 | 10515 | 140.66 | 97.70 | 43.67 | 0.27 (9.77) | true | 0.00/1.00 | 2981.4/2978.1 | REPORT |
| AFTER | pr_head | 2 | 1024 | 10515 | 2041.95 | 2046.90 | -8.00 | 4.00 (204.69) | true | 0.00/1.00 | 2982.3/2976.5 | REPORT |

Ratio = AFTER / BEFORE on diff_median_ns (ours - bare overhead); < 1 means AFTER lower overhead.
| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4 | 64.27 | 51.52 | 0.8016 |
| 1 | 64 | 55.60 | 44.57 | 0.8016 |
| 1 | 1024 | 16.50 | -3.00 | -0.1818 |
| 2 | 4 | 63.74 | 52.92 | 0.8302 |
| 2 | 64 | 58.03 | 43.67 | 0.7525 |
| 2 | 1024 | -58.00 | -8.00 | 0.1379 |

n=4 gate (AFTER diff <= 60 ns and A/A valid): PASS (1: diff=51.52 within60=true valid=true, 2: diff=52.92 within60=true valid=true)


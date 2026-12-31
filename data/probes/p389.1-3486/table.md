BEFORE (pr_base): 3ad34cdb6f4fb9ea16d710a921764c43fc4bea87
AFTER  (pr_head): ce5ea26abbb0d127b87583c53e5b64799a55a2e3

Six cut-slower cells re-measured in job 10517 (4 alternating rounds ABBA).
Per-round values are Criterion median ns; `ratio rN = after rN / before rN`.
The 4-round ratio is `after_median / before_median` on the medians of the 4
round medians. A/A is the same-side half-ratio `median(r3,r4)/median(r1,r2)`.

| threads | case | before r1 ns | before r2 ns | before r3 ns | before r4 ns | after r1 ns | after r2 ns | after r3 ns | after r4 ns | ratio r1 | ratio r2 | ratio r3 | ratio r4 | before med ns | after med ns | 4-round ratio | A/A before | A/A after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `log_softmax/f64/1024x1024/axis0/eager_backward` | 1147448.2 | 1149820.7 | 1154584.0 | 1169529.4 | 1235023.2 | 1224081.0 | 1178252.2 | 1260473.8 | 1.0763 | 1.0646 | 1.0205 | 1.0778 | 1152202.4 | 1229552.1 | 1.0671 | 1.0117 | 0.9917 |
| 1 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3971965.9 | 3962768.8 | 3985560.4 | 3982268.3 | 4266041.2 | 4268551.3 | 4279898.3 | 4278731.8 | 1.0740 | 1.0772 | 1.0739 | 1.0744 | 3977117.1 | 4273641.5 | 1.0746 | 1.0042 | 1.0028 |
| 1 | `log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 4871435.5 | 4947108.2 | 4832429.0 | 4902583.5 | 4992371.5 | 5066171.2 | 5028166.2 | 5141537.8 | 1.0248 | 1.0241 | 1.0405 | 1.0487 | 4887009.5 | 5047168.7 | 1.0328 | 0.9915 | 1.0111 |
| 8 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 596006.5 | 598966.4 | 592072.7 | 590073.0 | 616218.4 | 614944.6 | 610613.2 | 611107.2 | 1.0339 | 1.0267 | 1.0313 | 1.0356 | 594039.6 | 613025.9 | 1.0320 | 0.9893 | 0.9923 |
| 8 | `softmax/f64/1024x1024/axis1/eager_backward` | 269640.7 | 267166.6 | 267123.4 | 272973.2 | 262504.2 | 265084.1 | 267502.4 | 266054.2 | 0.9735 | 0.9922 | 1.0014 | 0.9747 | 268403.7 | 265569.2 | 0.9894 | 1.0061 | 1.0113 |
| 8 | `softmax/f64/1024x1024/axis1/traced_forward_backward` | 1127250.6 | 1114255.1 | 1134132.5 | 1126778.2 | 1038432.2 | 1032681.7 | 1035252.3 | 1037243.1 | 0.9212 | 0.9268 | 0.9128 | 0.9205 | 1127014.4 | 1036247.7 | 0.9195 | 1.0087 | 1.0007 |

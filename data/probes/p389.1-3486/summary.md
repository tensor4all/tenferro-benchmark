# p389.1 tenferro-rs#3486 SoftmaxRow VJP summary

- threads=1: n=68 geomean=0.8519 median=0.9628 min=0.2904 max=1.0746 over_1.05=2
- threads=8: n=64 geomean=0.8838 median=0.9665 min=0.3977 max=1.0320 over_1.05=0
- ALL: n=132 geomean=0.8672 median=0.9649 min=0.2904 max=1.0746 over_1.05=2

## Cases above 1.05

| threads | case | before ns | after ns | ratio |
| --- | --- | ---: | ---: | ---: |
| 1 | `log_softmax/f64/1024x1024/axis0/eager_backward` | 1152202.4 | 1229552.1 | 1.0671 |
| 1 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3977117.1 | 4273641.5 | 1.0746 |


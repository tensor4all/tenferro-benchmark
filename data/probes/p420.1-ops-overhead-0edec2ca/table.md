BEFORE (previous_head): 1b426e72cb051c60ce54fc140260c2ec1cdd2e23
AFTER  (pr_head):       0edec2cab3abc6dd0b389f2231221c32a8b64c69

Gate rows: ops unary neg n=4 (limit 60 ns), n=64/1024 report; contraction
matmul n=2 (limit 60 ns). Diff = median of 30 paired block differences
(ours - bare); A/A control valid when <= max(5 ns, 10% of bare median);
INVALID is never PASS.

## Launch summary per arm (10 process launches per arm, alternating)

| suite | row | arm | launches | ours med ns | bare med ns | diff med ns | diff min ns | diff max ns | PASS | FAIL | INVALID | MHz med/min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ops | neg n=4 | BEFORE | 10 | 242.7 | 63.9 | 179.8 | 169.3 | 197.4 | 0 | 10 | 0 | 2982.0/2966.6 |
| ops | neg n=64 | BEFORE | 10 | 270.4 | 73.8 | 196.6 | 189.1 | 215.2 | 0 | 0 | 0 | 2981.6/2964.2 |
| ops | neg n=1024 | BEFORE | 10 | 716.7 | 155.8 | 559.8 | 532.0 | 580.0 | 0 | 0 | 0 | 2981.8/2960.8 |
| contraction | matmul n=2 | BEFORE | 10 | 534.8 | 126.2 | 408.3 | 403.7 | 412.5 | 0 | 10 | 0 | 2981.5/2974.8 |
| ops | neg n=4 | AFTER | 10 | 244.4 | 63.8 | 178.3 | 168.1 | 189.4 | 0 | 10 | 0 | 2982.2/2964.6 |
| ops | neg n=64 | AFTER | 10 | 270.6 | 72.7 | 193.8 | 187.5 | 208.2 | 0 | 0 | 0 | 2981.9/2966.2 |
| ops | neg n=1024 | AFTER | 10 | 710.5 | 155.0 | 548.8 | 528.5 | 574.0 | 0 | 0 | 0 | 2982.4/2961.4 |
| contraction | matmul n=2 | AFTER | 10 | 483.8 | 128.4 | 355.4 | 342.1 | 357.1 | 0 | 10 | 0 | 2981.5/2975.3 |

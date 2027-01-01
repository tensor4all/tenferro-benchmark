# p428.1 / p428.2 keyaki first-touch — Full Harvested Tables

Generated from `results/tenferro_rows.tsv` + `results/tenferro_rows_job3.tsv` (1,655 rows) and `results/gemm71_rows.tsv` + `results/gemm71_rows_job3.tsv` (315 rows) by `scripts/harvest.py`.

## Built Binaries & Lockfiles

| build_label | bin_sha256 | lock_sha256 | git_head | gemm_head |
| --- | --- | --- | --- | --- |
| `gemm71` | `d8f64949b1b903a17cfe1ba3c2a182193be02553dc4b26b2964668090f2acd54` | `c75223f324882ba14ee5804161eab048d574d5d84152be8c824e2d8ee9c76e77` | `6330e804800ab07eaeb61c263599cb8ea14598a7` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |
| `main_base` | `49446025653419d37158fd96d1e049ce156a3527e161f4ea0f42a6e73b7349e8` | `34a8ff1e0ead6066acdc975da85dd9878fca666465cfc49a282534ab9155d927` | `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `main_proto` | `15d0518517135855313ab082aee1416fb2390c5e04a82ba3e97b093592b24661` | `8e392c82100543612bf930465b3931560b244b03cf5e49fb0413cae74e5c028c` | `16ae10cd63ebf643d893cce5940b55f263aa1d8b` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `main_proto_71` | `501d1a75e1af54e0fc62eb5dc13f0f591d4ee4a697dfcf81abffa32979480fd6` | `a96c459145ce41d9f59659b32b37b86c2e8584261482b3a700ad8e8f9836aedd` | `16ae10cd63ebf643d893cce5940b55f263aa1d8b` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |
| `oneroute_proto` | `4e26bc62b178c9e89c255b0021f5f448e2fa8bf52624a80d756de06f7e73e5a7` | `82f4ae1b60e9953b65e70f3675e9149e9200c6be177764c75aece4a4ee8ea4a2` | `4ab55ac3c1166c448cb0a168916afe928d67d2ca` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `oneroute_proto_71` | `936b97546ddc86a56d7e2a9abaff1d3cd891a0d52fab7821f94c645c056cc92f` | `3d69d49ed1af6854e81dfa6a18e42513afb4bb00efe369b77ad08894f716808e` | `4ab55ac3c1166c448cb0a168916afe928d67d2ca` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |

## Complete Grouped Summary (`tenferro_rows.tsv`: 535 groups)

| suite | build_label | arm | op | shape | T | mode | ft_mode | strips | pool | n | med_ms | iqr_ms | min..max ms | GF/s | med_minflt | flt/page | MHz med/min |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hero_3517_main` | `main_base` | `main_base` | `dot` | `500x2000x250000` | 60 | `fresh` | `unset` | `unset` | `default` | 4 | 5282.54 | 9.88 | 5271.11..5290.74 | 94.7 | 4,737,014 | 19.40 | 2000/1995 |
| `hero_3517_main` | `main_proto` | `main_now` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `unset` | `default` | 4 | 5278.23 | 24.81 | 5260.13..5298.33 | 94.7 | 4,736,700 | 19.40 | 2000/1982 |
| `hero_3517_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 4 | 562.15 | 4.36 | 554.23..562.55 | 889.4 | 244,141 | 1.00 | 2000/1993 |
| `hero_3517_main` | `main_proto` | `main_madvise` | `dot` | `500x2000x250000` | 60 | `fresh` | `madvise` | `unset` | `default` | 4 | 615.60 | 3.53 | 611.46..617.12 | 812.2 | 46,880 | 0.19 | 2000/1990 |
| `hero_3517_main` | `main_proto` | `main_touch_madvise` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 4 | 527.74 | 2.89 | 524.36..528.92 | 947.4 | 1,416 | 0.01 | 2000/1999 |
| `hero_3517_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x250000` | 60 | `kept` | `off` | `unset` | `default` | 4 | 519.93 | 3.04 | 516.58..520.93 | 961.7 | 0 | 0.00 | 2000/1906 |
| `hero_3517_main` | `main_proto_71` | `main_71_base` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `baseline` | `default` | 4 | 5269.79 | 10.18 | 5261.22..5276.10 | 94.9 | 4,737,803 | 19.41 | 2000/1989 |
| `hero_3517_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `first` | `default` | 4 | 504.73 | 3.77 | 502.24..506.71 | 990.6 | 244,142 | 1.00 | 2000/1989 |
| `hero_3517_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `all` | `default` | 4 | 363.37 | 1.39 | 361.09..363.69 | 1376.0 | 244,144 | 1.00 | 2000/1951 |
| `hero_3517_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `first` | `default` | 4 | 511.69 | 2.63 | 510.94..514.86 | 977.1 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_main` | `main_proto_71` | `main_both_all` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `all` | `default` | 4 | 369.90 | 0.94 | 369.15..370.33 | 1351.7 | 244,141 | 1.00 | 2000/1958 |
| `hero_3517_main` | `main_base` | `main_base` | `dot` | `500x2000x250000` | 32 | `fresh` | `unset` | `unset` | `default` | 3 | 4186.09 | 53.96 | 4140.30..4194.26 | 119.4 | 3,742,758 | 15.33 | 2000/1990 |
| `hero_3517_main` | `main_proto` | `main_now` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 4124.13 | 54.03 | 4120.42..4174.45 | 121.2 | 3,743,416 | 15.33 | 2000/1989 |
| `hero_3517_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 848.08 | 13.55 | 847.19..860.74 | 589.6 | 244,141 | 1.00 | 2000/1860 |
| `hero_3517_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x250000` | 32 | `kept` | `off` | `unset` | `default` | 3 | 803.57 | 2.02 | 803.12..805.14 | 622.2 | 0 | 0.00 | 2000/1655 |
| `hero_3517_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `first` | `default` | 3 | 799.28 | 6.06 | 798.97..805.03 | 625.6 | 244,147 | 1.00 | 2000/1798 |
| `hero_3517_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `all` | `default` | 3 | 594.76 | 0.99 | 594.76..595.76 | 840.7 | 244,147 | 1.00 | 2000/1800 |
| `hero_3517_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 812.02 | 10.86 | 801.31..812.17 | 615.8 | 244,141 | 1.00 | 2000/2000 |
| `hero_3517_main` | `main_proto_71` | `main_both_all` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `all` | `default` | 3 | 596.81 | 1.44 | 596.42..597.86 | 837.8 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_main` | `main_base` | `main_base` | `dot` | `500x2000x250000` | 16 | `fresh` | `unset` | `unset` | `default` | 3 | 3818.16 | 58.98 | 3798.88..3857.86 | 130.9 | 3,318,440 | 13.59 | 2000/1918 |
| `hero_3517_main` | `main_proto` | `main_now` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 3816.75 | 54.70 | 3815.95..3870.65 | 131.0 | 3,322,593 | 13.61 | 2000/1773 |
| `hero_3517_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1461.48 | 15.41 | 1456.62..1472.03 | 342.1 | 244,141 | 1.00 | 2000/1799 |
| `hero_3517_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x250000` | 16 | `kept` | `off` | `unset` | `default` | 3 | 1407.99 | 1.58 | 1406.49..1408.07 | 355.1 | 0 | 0.00 | 2000/1989 |
| `hero_3517_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `first` | `default` | 3 | 1417.42 | 7.49 | 1412.28..1419.76 | 352.8 | 244,150 | 1.00 | 2000/1736 |
| `hero_3517_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `all` | `default` | 3 | 1143.24 | 4.58 | 1140.34..1144.92 | 437.4 | 244,152 | 1.00 | 2000/1748 |
| `hero_3517_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 1401.83 | 7.06 | 1401.80..1408.86 | 356.7 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_main` | `main_proto_71` | `main_both_all` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `all` | `default` | 3 | 1127.03 | 2.04 | 1125.00..1127.04 | 443.6 | 244,141 | 1.00 | 2000/1797 |
| `hero_3517_main` | `main_base` | `main_base` | `dot` | `500x2000x250000` | 8 | `fresh` | `unset` | `unset` | `default` | 3 | 3111.65 | 21.07 | 3094.95..3116.02 | 160.7 | 1,151,072 | 4.71 | 2000/1940 |
| `hero_3517_main` | `main_proto` | `main_now` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 3101.68 | 10.60 | 3092.41..3103.01 | 161.2 | 1,147,793 | 4.70 | 2000/1550 |
| `hero_3517_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2646.24 | 12.56 | 2638.65..2651.21 | 188.9 | 244,141 | 1.00 | 2000/1920 |
| `hero_3517_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x250000` | 8 | `kept` | `off` | `unset` | `default` | 3 | 2573.48 | 13.62 | 2567.14..2580.76 | 194.3 | 0 | 0.00 | 2000/2000 |
| `hero_3517_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `first` | `default` | 3 | 2562.22 | 3.98 | 2560.46..2564.44 | 195.1 | 244,169 | 1.00 | 2000/1800 |
| `hero_3517_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `all` | `default` | 3 | 2237.92 | 7.99 | 2235.95..2243.94 | 223.4 | 244,174 | 1.00 | 2000/1721 |
| `hero_3517_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 2570.25 | 8.66 | 2567.11..2575.78 | 194.5 | 244,141 | 1.00 | 2000/1800 |
| `hero_3517_main` | `main_proto_71` | `main_both_all` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `all` | `default` | 3 | 2236.93 | 5.43 | 2235.52..2240.96 | 223.5 | 244,141 | 1.00 | 2000/1927 |
| `k64_vs_k65` | `main_proto` | `main_now` | `dot` | `500x64x250000` | 60 | `fresh` | `off` | `unset` | `default` | 4 | 58.01 | 0.44 | 57.86..58.70 | 275.8 | 244,141 | 1.00 | 2000/1919 |
| `k64_vs_k65` | `main_proto` | `main_now` | `dot` | `500x65x250000` | 60 | `fresh` | `off` | `unset` | `default` | 4 | 4718.94 | 52.26 | 4686.03..4748.11 | 3.5 | 4,764,108 | 19.51 | 2000/1989 |
| `k64_vs_k65` | `main_proto` | `main_touched_first` | `dot` | `500x64x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 4 | 66.77 | 0.51 | 66.36..67.15 | 239.6 | 244,141 | 1.00 | 2000/1941 |
| `k64_vs_k65` | `main_proto` | `main_touched_first` | `dot` | `500x65x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 4 | 94.97 | 0.84 | 94.53..95.39 | 171.1 | 244,141 | 1.00 | 2000/1848 |
| `k64_vs_k65` | `main_proto` | `main_touched_output` | `dot` | `500x64x250000` | 60 | `kept` | `off` | `unset` | `default` | 4 | 16.44 | 0.07 | 16.32..16.45 | 973.2 | 0 | 0.00 | 2000/2000 |
| `k64_vs_k65` | `main_proto` | `main_touched_output` | `dot` | `500x65x250000` | 60 | `kept` | `off` | `unset` | `default` | 4 | 47.05 | 0.27 | 46.68..47.17 | 345.4 | 0 | 0.00 | 2000/2000 |
| `k64_vs_k65` | `main_proto_71` | `main_71_first` | `dot` | `500x64x250000` | 60 | `fresh` | `off` | `first` | `default` | 4 | 58.07 | 0.14 | 58.00..58.18 | 275.5 | 244,141 | 1.00 | 2000/1939 |
| `k64_vs_k65` | `main_proto_71` | `main_71_first` | `dot` | `500x65x250000` | 60 | `fresh` | `off` | `first` | `default` | 4 | 58.20 | 0.35 | 57.81..58.49 | 279.2 | 244,141 | 1.00 | 2000/1926 |
| `k64_vs_k65` | `main_proto_71` | `main_71_all` | `dot` | `500x64x250000` | 60 | `fresh` | `off` | `all` | `default` | 4 | 58.17 | 0.25 | 57.85..58.26 | 275.0 | 244,142 | 1.00 | 2000/1948 |
| `k64_vs_k65` | `main_proto_71` | `main_71_all` | `dot` | `500x65x250000` | 60 | `fresh` | `off` | `all` | `default` | 4 | 58.14 | 0.29 | 57.97..58.39 | 279.5 | 244,142 | 1.00 | 2000/1948 |
| `k64_vs_k65` | `main_proto_71` | `main_both_first` | `dot` | `500x64x250000` | 60 | `fresh` | `touch` | `first` | `default` | 4 | 64.52 | 6.37 | 61.09..69.25 | 248.3 | 244,141 | 1.00 | 2000/1950 |
| `k64_vs_k65` | `main_proto_71` | `main_both_first` | `dot` | `500x65x250000` | 60 | `fresh` | `touch` | `first` | `default` | 4 | 61.47 | 2.40 | 61.06..65.49 | 264.4 | 244,141 | 1.00 | 2000/1906 |
| `k64_vs_k65` | `main_proto` | `main_now` | `dot` | `500x64x250000` | 8 | `fresh` | `off` | `unset` | `default` | 4 | 170.93 | 2.15 | 169.55..172.59 | 93.6 | 244,170 | 1.00 | 2000/1631 |
| `k64_vs_k65` | `main_proto` | `main_now` | `dot` | `500x65x250000` | 8 | `fresh` | `off` | `unset` | `default` | 4 | 1264.10 | 8.40 | 1257.36..1268.87 | 12.9 | 1,709,974 | 7.00 | 2000/1676 |
| `k64_vs_k65` | `main_proto` | `main_touched_first` | `dot` | `500x64x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 4 | 160.14 | 1.49 | 159.22..162.07 | 99.9 | 244,141 | 1.00 | 2000/1768 |
| `k64_vs_k65` | `main_proto` | `main_touched_first` | `dot` | `500x65x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 4 | 213.64 | 0.72 | 213.19..214.42 | 76.1 | 244,141 | 1.00 | 2000/1730 |
| `k64_vs_k65` | `main_proto` | `main_touched_output` | `dot` | `500x64x250000` | 8 | `kept` | `off` | `unset` | `default` | 4 | 91.46 | 0.27 | 91.13..91.64 | 174.9 | 0 | 0.00 | 2000/1696 |
| `k64_vs_k65` | `main_proto` | `main_touched_output` | `dot` | `500x65x250000` | 8 | `kept` | `off` | `unset` | `default` | 4 | 145.63 | 1.01 | 145.14..146.21 | 111.6 | 0 | 0.00 | 2000/1963 |
| `k64_vs_k65` | `main_proto_71` | `main_71_first` | `dot` | `500x64x250000` | 8 | `fresh` | `off` | `first` | `default` | 4 | 172.19 | 0.87 | 170.99..172.48 | 92.9 | 244,168 | 1.00 | 2000/1869 |
| `k64_vs_k65` | `main_proto_71` | `main_71_first` | `dot` | `500x65x250000` | 8 | `fresh` | `off` | `first` | `default` | 4 | 171.03 | 2.13 | 169.56..171.99 | 95.0 | 244,168 | 1.00 | 2000/1800 |
| `k64_vs_k65` | `main_proto_71` | `main_71_all` | `dot` | `500x64x250000` | 8 | `fresh` | `off` | `all` | `default` | 4 | 171.96 | 2.05 | 171.44..175.05 | 93.0 | 244,167 | 1.00 | 2000/1616 |
| `k64_vs_k65` | `main_proto_71` | `main_71_all` | `dot` | `500x65x250000` | 8 | `fresh` | `off` | `all` | `default` | 4 | 172.26 | 1.29 | 170.94..172.92 | 94.3 | 244,164 | 1.00 | 2000/1799 |
| `k64_vs_k65` | `main_proto_71` | `main_both_first` | `dot` | `500x64x250000` | 8 | `fresh` | `touch` | `first` | `default` | 4 | 160.12 | 0.69 | 159.78..160.67 | 99.9 | 244,141 | 1.00 | 2000/1774 |
| `k64_vs_k65` | `main_proto_71` | `main_both_first` | `dot` | `500x65x250000` | 8 | `fresh` | `touch` | `first` | `default` | 4 | 162.14 | 1.94 | 161.76..165.05 | 100.2 | 244,141 | 1.00 | 2000/1746 |
| `pool_cap_control` | `main_proto` | `main_pool100m_off` | `dot` | `500x2000x250000` | 60 | `pool_default` | `off` | `unset` | `default` | 4 | 5281.92 | 19.00 | 5273.50..5307.57 | 94.7 | 4,737,270 | 19.40 | 2000/1990 |
| `pool_cap_control` | `main_proto` | `main_pool2g_off` | `dot` | `500x2000x250000` | 60 | `pool_2g` | `off` | `unset` | `2147483648` | 4 | 518.24 | 8.49 | 510.18..524.13 | 964.8 | 0 | 0.00 | 2000/1989 |
| `pool_cap_control` | `main_proto` | `main_pool100m_touch` | `dot` | `500x2000x250000` | 60 | `pool_default` | `touch` | `unset` | `default` | 4 | 557.63 | 5.74 | 554.22..561.41 | 896.7 | 244,141 | 1.00 | 2000/1980 |
| `pool_cap_control` | `main_proto` | `main_pool2g_touch` | `dot` | `500x2000x250000` | 60 | `pool_2g` | `touch` | `unset` | `2147483648` | 4 | 513.17 | 6.21 | 509.44..517.76 | 974.4 | 0 | 0.00 | 2000/1986 |
| `pool_cap_control` | `main_proto_71` | `main_71_pool100m_off` | `dot` | `500x2000x250000` | 60 | `pool_default` | `off` | `first` | `default` | 4 | 504.90 | 3.98 | 501.28..507.44 | 990.3 | 244,144 | 1.00 | 2000/2000 |
| `pool_cap_control` | `main_proto_71` | `main_71_pool2g_off` | `dot` | `500x2000x250000` | 60 | `pool_2g` | `off` | `first` | `2147483648` | 4 | 469.17 | 4.51 | 466.33..472.26 | 1065.7 | 0 | 0.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `2000x2000x2000` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 121.47 | 1.26 | 121.10..122.36 | 131.7 | 116,306 | 14.89 | 2000/1990 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x4096` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 73.96 | 0.90 | 73.76..74.67 | 110.8 | 77,475 | 19.37 | 2000/1987 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `2000x2000x2000` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 21.93 | 0.45 | 21.48..21.93 | 729.7 | 7,813 | 1.00 | 2000/1997 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x4096` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 10.91 | 0.27 | 10.74..11.01 | 751.0 | 4,001 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `2000x2000x2000` | 60 | `kept` | `off` | `unset` | `default` | 3 | 19.60 | 0.23 | 19.46..19.69 | 816.2 | 0 | 0.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x4096` | 60 | `kept` | `off` | `unset` | `default` | 3 | 9.96 | 0.26 | 9.73..9.98 | 822.3 | 0 | 0.00 | 2000/1982 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `2000x2000x2000` | 60 | `fresh` | `off` | `first` | `default` | 3 | 123.45 | 1.41 | 122.51..123.91 | 129.6 | 116,738 | 14.94 | 2000/1994 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x4096` | 60 | `fresh` | `off` | `first` | `default` | 3 | 10.94 | 0.16 | 10.89..11.05 | 748.8 | 4,002 | 1.00 | 2000/1983 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `2000x2000x2000` | 60 | `fresh` | `off` | `all` | `default` | 3 | 122.55 | 1.06 | 121.82..122.88 | 130.6 | 116,922 | 14.96 | 2000/1996 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x4096` | 60 | `fresh` | `off` | `all` | `default` | 3 | 11.43 | 0.67 | 10.80..11.47 | 716.7 | 4,001 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `2000x2000x2000` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 21.91 | 0.16 | 21.75..21.91 | 730.3 | 7,813 | 1.00 | 2000/1993 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x4096` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 11.35 | 0.07 | 11.30..11.37 | 721.6 | 4,001 | 1.00 | 2000/1992 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `2000x2000x2000` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 69.20 | 0.40 | 68.84..69.24 | 231.2 | 58,281 | 7.46 | 2000/1964 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x4096` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 61.42 | 0.49 | 61.08..61.58 | 133.4 | 61,088 | 15.27 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `2000x2000x2000` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 27.07 | 0.11 | 27.02..27.13 | 591.0 | 7,813 | 1.00 | 2000/1631 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x4096` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 15.42 | 0.23 | 15.32..15.55 | 531.2 | 4,001 | 1.00 | 2000/1640 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `2000x2000x2000` | 32 | `kept` | `off` | `unset` | `default` | 3 | 24.85 | 0.08 | 24.82..24.90 | 643.8 | 0 | 0.00 | 2000/1813 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x4096` | 32 | `kept` | `off` | `unset` | `default` | 3 | 14.41 | 0.12 | 14.31..14.43 | 568.4 | 0 | 0.00 | 2000/1998 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `2000x2000x2000` | 32 | `fresh` | `off` | `first` | `default` | 3 | 69.02 | 0.54 | 68.75..69.29 | 231.8 | 58,085 | 7.43 | 2000/1996 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x4096` | 32 | `fresh` | `off` | `first` | `default` | 3 | 14.90 | 0.10 | 14.81..14.90 | 549.9 | 4,002 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `2000x2000x2000` | 32 | `fresh` | `off` | `all` | `default` | 3 | 68.61 | 0.17 | 68.49..68.67 | 233.2 | 58,159 | 7.44 | 2000/1634 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x4096` | 32 | `fresh` | `off` | `all` | `default` | 3 | 13.55 | 0.16 | 13.46..13.62 | 604.6 | 4,002 | 1.00 | 2000/1966 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `2000x2000x2000` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 27.28 | 0.35 | 27.00..27.35 | 586.5 | 7,813 | 1.00 | 2000/1988 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x4096` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 15.17 | 0.02 | 15.16..15.19 | 540.2 | 4,001 | 1.00 | 2000/1996 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `2000x2000x2000` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 59.59 | 0.37 | 59.25..59.61 | 268.5 | 31,896 | 4.08 | 2000/1855 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x4096` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 58.66 | 1.24 | 58.07..59.31 | 139.7 | 53,261 | 13.31 | 2000/1993 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `2000x2000x2000` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 45.54 | 0.71 | 45.00..45.71 | 351.4 | 7,813 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x4096` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 25.26 | 0.18 | 25.11..25.30 | 324.3 | 4,001 | 1.00 | 2000/1653 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `2000x2000x2000` | 16 | `kept` | `off` | `unset` | `default` | 3 | 42.18 | 0.20 | 42.13..42.32 | 379.4 | 0 | 0.00 | 2000/1990 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x4096` | 16 | `kept` | `off` | `unset` | `default` | 3 | 24.24 | 0.04 | 24.21..24.25 | 337.9 | 0 | 0.00 | 2000/1704 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `2000x2000x2000` | 16 | `fresh` | `off` | `first` | `default` | 3 | 44.89 | 0.02 | 44.88..44.90 | 356.4 | 7,814 | 1.00 | 2000/1816 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x4096` | 16 | `fresh` | `off` | `first` | `default` | 3 | 24.90 | 0.14 | 24.79..24.93 | 329.0 | 4,002 | 1.00 | 2000/1745 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `2000x2000x2000` | 16 | `fresh` | `off` | `all` | `default` | 3 | 48.97 | 0.24 | 48.84..49.08 | 326.7 | 7,814 | 1.00 | 2000/1868 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x4096` | 16 | `fresh` | `off` | `all` | `default` | 3 | 22.64 | 0.12 | 22.58..22.70 | 361.9 | 4,002 | 1.00 | 2000/1988 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `2000x2000x2000` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 45.41 | 0.45 | 45.36..45.81 | 352.4 | 7,813 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x4096` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 24.70 | 0.06 | 24.66..24.72 | 331.6 | 4,001 | 1.00 | 2000/1971 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `2000x2000x2000` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 87.50 | 0.25 | 87.30..87.55 | 182.9 | 17,891 | 2.29 | 2000/1799 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x4096` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 52.73 | 0.22 | 52.58..52.80 | 155.4 | 19,692 | 4.92 | 2000/1921 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `2000x2000x2000` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 83.66 | 0.43 | 83.49..83.92 | 191.2 | 7,813 | 1.00 | 2000/1984 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x4096` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 44.56 | 0.10 | 44.47..44.58 | 183.8 | 4,001 | 1.00 | 2000/2000 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `2000x2000x2000` | 8 | `kept` | `off` | `unset` | `default` | 3 | 79.61 | 0.32 | 79.29..79.61 | 201.0 | 0 | 0.00 | 2000/1799 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x4096` | 8 | `kept` | `off` | `unset` | `default` | 3 | 43.27 | 0.02 | 43.26..43.28 | 189.3 | 0 | 0.00 | 2000/1800 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `2000x2000x2000` | 8 | `fresh` | `off` | `first` | `default` | 3 | 83.71 | 0.84 | 82.96..83.80 | 191.1 | 7,814 | 1.00 | 2000/1700 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x4096` | 8 | `fresh` | `off` | `first` | `default` | 3 | 43.91 | 0.26 | 43.91..44.17 | 186.6 | 4,002 | 1.00 | 2000/1600 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `2000x2000x2000` | 8 | `fresh` | `off` | `all` | `default` | 3 | 86.67 | 0.16 | 86.62..86.77 | 184.6 | 7,813 | 1.00 | 2000/1814 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x4096` | 8 | `fresh` | `off` | `all` | `default` | 3 | 41.04 | 0.23 | 41.00..41.24 | 199.6 | 4,002 | 1.00 | 2000/1940 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `2000x2000x2000` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 83.51 | 0.20 | 83.43..83.63 | 191.6 | 7,813 | 1.00 | 2000/1711 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x4096` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 44.14 | 0.56 | 43.63..44.19 | 185.6 | 4,001 | 1.00 | 2000/1800 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `2000x2000x2000` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 644.82 | 1.99 | 643.91..645.90 | 24.8 | 10,017 | 1.28 | 2000/1696 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x4096` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 327.73 | 0.87 | 327.08..327.94 | 25.0 | 4,001 | 1.00 | 2000/1727 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `2000x2000x2000` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 641.37 | 1.30 | 641.10..642.40 | 24.9 | 10,015 | 1.28 | 2000/1800 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x4096` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 325.30 | 0.51 | 325.04..325.55 | 25.2 | 4,001 | 1.00 | 2000/1833 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `2000x2000x2000` | 1 | `kept` | `off` | `unset` | `default` | 3 | 643.45 | 5.08 | 640.94..646.02 | 24.9 | 10,016 | 1.28 | 2000/2000 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x4096` | 1 | `kept` | `off` | `unset` | `default` | 3 | 327.45 | 1.34 | 326.55..327.89 | 25.0 | 4,000 | 1.00 | 2000/1796 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `2000x2000x2000` | 1 | `fresh` | `off` | `first` | `default` | 3 | 642.11 | 2.61 | 641.64..644.25 | 24.9 | 10,015 | 1.28 | 2000/1758 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x4096` | 1 | `fresh` | `off` | `first` | `default` | 3 | 326.48 | 2.02 | 326.04..328.06 | 25.1 | 4,001 | 1.00 | 2000/1812 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `2000x2000x2000` | 1 | `fresh` | `off` | `all` | `default` | 3 | 644.33 | 0.91 | 643.47..644.38 | 24.8 | 10,018 | 1.28 | 2000/1600 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x4096` | 1 | `fresh` | `off` | `all` | `default` | 3 | 326.49 | 0.72 | 326.19..326.90 | 25.1 | 4,001 | 1.00 | 2000/1798 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `2000x2000x2000` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 641.79 | 3.70 | 641.56..645.26 | 24.9 | 10,019 | 1.28 | 2000/1596 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x4096` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 326.86 | 2.13 | 325.52..327.65 | 25.1 | 4,001 | 1.00 | 2000/1800 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x62500` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 1290.40 | 54.56 | 1281.14..1335.70 | 96.9 | 1,185,540 | 19.42 | 2000/1913 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x62500` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 147.24 | 3.36 | 145.91..149.27 | 849.0 | 61,036 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x62500` | 60 | `kept` | `off` | `unset` | `default` | 3 | 132.42 | 2.48 | 131.86..134.34 | 944.0 | 0 | 0.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x62500` | 60 | `fresh` | `off` | `first` | `default` | 3 | 130.44 | 1.53 | 130.03..131.55 | 958.3 | 61,036 | 1.00 | 2000/2000 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x62500` | 60 | `fresh` | `off` | `all` | `default` | 3 | 91.49 | 2.34 | 91.34..93.68 | 1366.2 | 61,036 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x62500` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 132.85 | 2.79 | 132.00..134.80 | 940.9 | 61,036 | 1.00 | 2000/2000 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x62500` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 1049.02 | 21.87 | 1041.73..1063.60 | 119.2 | 939,365 | 15.39 | 2000/1988 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x62500` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 217.86 | 1.15 | 217.18..218.34 | 573.8 | 61,036 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x62500` | 32 | `kept` | `off` | `unset` | `default` | 3 | 204.31 | 1.70 | 203.00..204.70 | 611.8 | 0 | 0.00 | 2000/2000 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x62500` | 32 | `fresh` | `off` | `first` | `default` | 3 | 203.32 | 0.76 | 202.65..203.41 | 614.8 | 61,037 | 1.00 | 2000/1721 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x62500` | 32 | `fresh` | `off` | `all` | `default` | 3 | 151.36 | 0.20 | 151.28..151.48 | 825.9 | 61,037 | 1.00 | 2000/1800 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x62500` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 203.39 | 1.11 | 202.77..203.88 | 614.6 | 61,036 | 1.00 | 2000/1918 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x62500` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 964.69 | 22.72 | 964.01..986.73 | 129.6 | 831,386 | 13.62 | 2000/1799 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x62500` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 370.41 | 1.17 | 370.18..371.35 | 337.5 | 61,036 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x62500` | 16 | `kept` | `off` | `unset` | `default` | 3 | 354.19 | 0.97 | 353.56..354.53 | 352.9 | 0 | 0.00 | 2000/1792 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x62500` | 16 | `fresh` | `off` | `first` | `default` | 3 | 359.04 | 1.53 | 358.19..359.72 | 348.1 | 61,040 | 1.00 | 2000/2000 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x62500` | 16 | `fresh` | `off` | `all` | `default` | 3 | 289.61 | 0.95 | 288.88..289.84 | 431.6 | 61,038 | 1.00 | 2000/1989 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x62500` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 354.37 | 0.96 | 354.36..355.32 | 352.7 | 61,036 | 1.00 | 2000/1799 |
| `controls_main` | `main_proto` | `main_now` | `dot` | `500x2000x62500` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 787.04 | 1.55 | 785.82..787.38 | 158.8 | 295,331 | 4.84 | 2000/1764 |
| `controls_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x62500` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 662.25 | 1.87 | 661.26..663.13 | 188.8 | 61,036 | 1.00 | 2000/1799 |
| `controls_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x62500` | 8 | `kept` | `off` | `unset` | `default` | 3 | 643.44 | 3.01 | 641.60..644.61 | 194.3 | 0 | 0.00 | 2000/1868 |
| `controls_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x62500` | 8 | `fresh` | `off` | `first` | `default` | 3 | 642.99 | 2.77 | 642.79..645.56 | 194.4 | 61,039 | 1.00 | 2000/1691 |
| `controls_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x62500` | 8 | `fresh` | `off` | `all` | `default` | 3 | 564.51 | 0.38 | 564.30..564.69 | 221.4 | 61,040 | 1.00 | 2000/1686 |
| `controls_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x62500` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 646.09 | 0.35 | 646.07..646.42 | 193.5 | 61,036 | 1.00 | 2000/1798 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_now` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `unset` | `default` | 4 | 5269.12 | 75.45 | 5201.02..5326.02 | 94.9 | 4,735,753 | 19.40 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 4 | 552.70 | 6.48 | 542.94..555.63 | 904.6 | 244,141 | 1.00 | 2000/1982 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_madvise` | `dot` | `500x2000x250000` | 60 | `fresh` | `madvise` | `unset` | `default` | 4 | 605.89 | 6.91 | 596.65..608.49 | 825.2 | 46,856 | 0.19 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touch_madvise` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 4 | 512.51 | 4.11 | 505.55..513.16 | 975.6 | 1,416 | 0.01 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_output` | `dot` | `500x2000x250000` | 60 | `kept` | `off` | `unset` | `default` | 4 | 517.17 | 2.81 | 515.60..519.12 | 966.8 | 0 | 0.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `first` | `default` | 4 | 498.04 | 3.66 | 496.63..502.92 | 1003.9 | 244,144 | 1.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_all` | `dot` | `500x2000x250000` | 60 | `fresh` | `off` | `all` | `default` | 4 | 360.94 | 0.86 | 360.50..362.13 | 1385.3 | 244,144 | 1.00 | 2000/2000 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_first` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `first` | `default` | 4 | 504.77 | 2.89 | 502.50..506.10 | 990.5 | 244,141 | 1.00 | 2000/2000 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_all` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `all` | `default` | 4 | 369.29 | 1.58 | 368.48..371.27 | 1354.0 | 244,141 | 1.00 | 2000/1946 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_now` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 4278.58 | 9.98 | 4271.66..4281.64 | 116.9 | 3,752,027 | 15.37 | 2000/1999 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 856.60 | 5.04 | 855.55..860.59 | 583.7 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_output` | `dot` | `500x2000x250000` | 32 | `kept` | `off` | `unset` | `default` | 3 | 815.30 | 5.97 | 814.39..820.36 | 613.3 | 0 | 0.00 | 2000/1629 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `first` | `default` | 3 | 803.18 | 5.18 | 800.66..805.84 | 622.5 | 244,145 | 1.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_all` | `dot` | `500x2000x250000` | 32 | `fresh` | `off` | `all` | `default` | 3 | 593.39 | 1.18 | 593.12..594.29 | 842.6 | 244,146 | 1.00 | 2000/1798 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_first` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 809.80 | 6.85 | 805.37..812.22 | 617.4 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_all` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `all` | `default` | 3 | 597.66 | 1.50 | 596.34..597.84 | 836.6 | 244,141 | 1.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_now` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 3967.98 | 27.49 | 3951.01..3978.50 | 126.0 | 3,359,609 | 13.76 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1465.15 | 16.87 | 1451.81..1468.68 | 341.3 | 244,141 | 1.00 | 2000/2000 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_output` | `dot` | `500x2000x250000` | 16 | `kept` | `off` | `unset` | `default` | 3 | 1419.15 | 1.08 | 1418.85..1419.93 | 352.3 | 0 | 0.00 | 2000/1989 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `first` | `default` | 3 | 1421.89 | 9.05 | 1414.18..1423.24 | 351.6 | 244,153 | 1.00 | 2000/1674 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_all` | `dot` | `500x2000x250000` | 16 | `fresh` | `off` | `all` | `default` | 3 | 1139.01 | 7.12 | 1137.91..1145.02 | 439.0 | 244,154 | 1.00 | 2000/1798 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_first` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 1406.19 | 6.07 | 1401.59..1407.66 | 355.6 | 244,141 | 1.00 | 2000/1990 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_all` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `all` | `default` | 3 | 1124.39 | 1.16 | 1124.07..1125.23 | 444.7 | 244,141 | 1.00 | 2000/1927 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_now` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 3118.48 | 15.69 | 3112.70..3128.38 | 160.3 | 1,152,863 | 4.72 | 2000/1648 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2630.23 | 21.62 | 2618.02..2639.64 | 190.1 | 244,141 | 1.00 | 2000/1800 |
| `hero_3517_oneroute` | `oneroute_proto` | `or_touched_output` | `dot` | `500x2000x250000` | 8 | `kept` | `off` | `unset` | `default` | 3 | 2571.42 | 10.94 | 2568.65..2579.59 | 194.4 | 0 | 0.00 | 2000/1954 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `first` | `default` | 3 | 2558.75 | 13.48 | 2557.41..2570.89 | 195.4 | 244,166 | 1.00 | 2000/1753 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_71_all` | `dot` | `500x2000x250000` | 8 | `fresh` | `off` | `all` | `default` | 3 | 2233.42 | 5.88 | 2229.37..2235.25 | 223.9 | 244,191 | 1.00 | 2000/1800 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_first` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 2568.30 | 5.47 | 2566.15..2571.62 | 194.7 | 244,141 | 1.00 | 2000/1913 |
| `hero_3517_oneroute` | `oneroute_proto_71` | `or_both_all` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `all` | `default` | 3 | 2236.65 | 2.83 | 2235.02..2237.85 | 223.6 | 244,141 | 1.00 | 2000/1798 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x62500` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 142.57 | 6.80 | 136.64..143.44 | 876.7 | 61,036 | 1.00 | 2000/1997 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 560.00 | 28.40 | 537.31..565.71 | 892.9 | 244,141 | 1.00 | 2000/2000 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x62500` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 142.33 | 11.85 | 136.60..148.45 | 878.2 | 61,036 | 1.00 | 2000/1988 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x250000` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 559.38 | 22.51 | 538.82..561.33 | 893.8 | 244,141 | 1.00 | 2000/1988 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x62500` | 60 | `kept` | `off` | `unset` | `default` | 3 | 129.80 | 6.44 | 125.02..131.47 | 963.0 | 0 | 0.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x250000` | 60 | `kept` | `off` | `unset` | `default` | 3 | 520.76 | 15.89 | 504.87..520.77 | 960.1 | 0 | 0.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x62500` | 60 | `kept` | `off` | `unset` | `default` | 3 | 131.64 | 4.61 | 128.38..132.99 | 949.5 | 0 | 0.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x250000` | 60 | `kept` | `off` | `unset` | `default` | 3 | 518.47 | 10.51 | 513.16..523.66 | 964.4 | 0 | 0.00 | 2000/1990 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x62500` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 217.27 | 1.12 | 217.00..218.13 | 575.3 | 61,036 | 1.00 | 2000/1799 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 853.72 | 12.11 | 851.92..864.02 | 585.7 | 244,141 | 1.00 | 2000/1916 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x62500` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 217.96 | 1.65 | 216.38..218.03 | 573.5 | 61,036 | 1.00 | 2000/1686 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x250000` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 852.29 | 13.04 | 851.60..864.64 | 586.6 | 244,141 | 1.00 | 2000/1799 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x62500` | 32 | `kept` | `off` | `unset` | `default` | 3 | 203.30 | 2.61 | 201.81..204.41 | 614.9 | 0 | 0.00 | 2000/1620 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x250000` | 32 | `kept` | `off` | `unset` | `default` | 3 | 811.29 | 11.94 | 806.35..818.28 | 616.3 | 0 | 0.00 | 2000/1994 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x62500` | 32 | `kept` | `off` | `unset` | `default` | 3 | 204.99 | 0.34 | 204.72..205.07 | 609.8 | 0 | 0.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x250000` | 32 | `kept` | `off` | `unset` | `default` | 3 | 822.86 | 14.08 | 811.16..825.25 | 607.6 | 0 | 0.00 | 2000/1798 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x62500` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 368.20 | 1.96 | 367.57..369.53 | 339.5 | 61,036 | 1.00 | 2000/1999 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1459.33 | 16.77 | 1454.62..1471.39 | 342.6 | 244,141 | 1.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x62500` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 368.20 | 2.75 | 365.65..368.40 | 339.5 | 61,036 | 1.00 | 2000/1725 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x250000` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1455.86 | 6.66 | 1452.19..1458.85 | 343.4 | 244,141 | 1.00 | 2000/1798 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x62500` | 16 | `kept` | `off` | `unset` | `default` | 3 | 354.24 | 1.64 | 353.89..355.54 | 352.9 | 0 | 0.00 | 2000/1989 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x250000` | 16 | `kept` | `off` | `unset` | `default` | 3 | 1411.00 | 3.70 | 1410.77..1414.47 | 354.4 | 0 | 0.00 | 2000/1751 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x62500` | 16 | `kept` | `off` | `unset` | `default` | 3 | 353.95 | 1.81 | 352.35..354.17 | 353.2 | 0 | 0.00 | 2000/1870 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x250000` | 16 | `kept` | `off` | `unset` | `default` | 3 | 1409.43 | 7.12 | 1402.98..1410.11 | 354.8 | 0 | 0.00 | 2000/1983 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x62500` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 660.26 | 2.98 | 658.42..661.40 | 189.3 | 61,036 | 1.00 | 2000/1800 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2629.90 | 12.73 | 2625.67..2638.40 | 190.1 | 244,141 | 1.00 | 2000/1721 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x62500` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 660.25 | 0.34 | 659.96..660.30 | 189.3 | 61,036 | 1.00 | 2000/1680 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x250000` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2634.15 | 13.03 | 2629.38..2642.41 | 189.8 | 244,141 | 1.00 | 2000/1805 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x62500` | 8 | `kept` | `off` | `unset` | `default` | 3 | 641.65 | 1.92 | 639.83..641.75 | 194.8 | 0 | 0.00 | 2000/1621 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x250000` | 8 | `kept` | `off` | `unset` | `default` | 3 | 2574.47 | 21.55 | 2558.48..2580.03 | 194.2 | 0 | 0.00 | 2000/1797 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x62500` | 8 | `kept` | `off` | `unset` | `default` | 3 | 642.68 | 0.63 | 642.60..643.23 | 194.5 | 0 | 0.00 | 2000/2000 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x250000` | 8 | `kept` | `off` | `unset` | `default` | 3 | 2575.66 | 10.26 | 2574.73..2584.99 | 194.1 | 0 | 0.00 | 2000/1799 |
| `aa_control` | `main_proto` | `aa_fresh_1` | `dot` | `500x2000x62500` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 4891.60 | 26.68 | 4884.12..4910.80 | 25.6 | 61,730 | 1.01 | 2000/1799 |
| `aa_control` | `main_proto` | `aa_fresh_2` | `dot` | `500x2000x62500` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 4897.45 | 26.06 | 4889.97..4916.02 | 25.5 | 61,729 | 1.01 | 2000/1800 |
| `aa_control` | `main_proto` | `aa_kept_1` | `dot` | `500x2000x62500` | 1 | `kept` | `off` | `unset` | `default` | 3 | 4889.23 | 15.76 | 4882.49..4898.25 | 25.6 | 61,728 | 1.01 | 2000/2000 |
| `aa_control` | `main_proto` | `aa_kept_2` | `dot` | `500x2000x62500` | 1 | `kept` | `off` | `unset` | `default` | 3 | 4894.25 | 27.92 | 4883.91..4911.83 | 25.5 | 61,728 | 1.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1MiB:500x2000x262` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 0.26 | 0.02 | 0.24..0.27 | 0.5 | 256 | 1.00 | 2000/1657 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `4MiB:500x2000x1048` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 0.49 | 0.02 | 0.47..0.49 | 1.1 | 1,024 | 1.00 | 2000/1986 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `16MiB:500x2000x4194` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 1.00 | 0.04 | 0.97..1.01 | 2.1 | 4,096 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `64MiB:500x2000x16777` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 3.49 | 0.16 | 3.37..3.53 | 2.4 | 16,384 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `256MiB:500x2000x67108` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 13.65 | 0.35 | 13.35..13.70 | 2.5 | 65,536 | 1.00 | 2000/1979 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1024MiB:500x2000x268435` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 53.04 | 0.48 | 52.96..53.45 | 2.5 | 262,144 | 1.00 | 2000/1924 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1MiB:500x2000x262` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 0.25 | 0.03 | 0.23..0.26 | 0.5 | 256 | 1.00 | 2000/1625 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `4MiB:500x2000x1048` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 0.54 | 0.04 | 0.52..0.56 | 1.0 | 1,024 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `16MiB:500x2000x4194` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 1.04 | 0.08 | 0.98..1.06 | 2.0 | 4,096 | 1.00 | 2000/1997 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `64MiB:500x2000x16777` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 4.20 | 0.21 | 3.99..4.20 | 2.0 | 16,384 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `256MiB:500x2000x67108` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 20.56 | 1.12 | 19.87..21.00 | 1.6 | 65,536 | 1.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1024MiB:500x2000x268435` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 79.89 | 0.30 | 79.86..80.16 | 1.7 | 262,144 | 1.00 | 2000/1807 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1MiB:500x2000x262` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.26 | 0.01 | 0.26..0.27 | 0.5 | 256 | 1.00 | 2000/1630 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `4MiB:500x2000x1048` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.48 | 0.06 | 0.48..0.54 | 1.1 | 1,024 | 1.00 | 2000/1985 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `16MiB:500x2000x4194` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.58 | 0.08 | 0.53..0.61 | 3.6 | 1,071 | 0.26 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `64MiB:500x2000x16777` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 2.90 | 0.18 | 2.74..2.92 | 2.9 | 1,095 | 0.07 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `256MiB:500x2000x67108` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 10.71 | 0.03 | 10.70..10.73 | 3.1 | 1,150 | 0.02 | 2000/1998 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1024MiB:500x2000x268435` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 37.62 | 0.09 | 37.59..37.68 | 3.6 | 1,534 | 0.01 | 2000/1954 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1MiB:500x2000x262` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.25 | 0.02 | 0.25..0.27 | 0.5 | 256 | 1.00 | 2000/1631 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `4MiB:500x2000x1048` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.56 | 0.06 | 0.54..0.60 | 0.9 | 1,024 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `16MiB:500x2000x4194` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.85 | 0.11 | 0.79..0.90 | 2.5 | 1,070 | 0.26 | 2000/1994 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `64MiB:500x2000x16777` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 3.16 | 0.44 | 3.02..3.46 | 2.7 | 1,095 | 0.07 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `256MiB:500x2000x67108` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 11.53 | 0.05 | 11.49..11.54 | 2.9 | 1,150 | 0.02 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1024MiB:500x2000x268435` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 48.48 | 0.32 | 48.27..48.59 | 2.8 | 1,534 | 0.01 | 2000/1902 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1MiB:500x2000x262` | 60 | `kept` | `off` | `unset` | `default` | 3 | 0.04 | 0.00 | 0.04..0.05 | 2.9 | 0 | 0.00 | 2000/1811 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `4MiB:500x2000x1048` | 60 | `kept` | `off` | `unset` | `default` | 3 | 0.07 | 0.00 | 0.07..0.07 | 8.0 | 0 | 0.00 | 2000/1813 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `16MiB:500x2000x4194` | 60 | `kept` | `off` | `unset` | `default` | 3 | 0.13 | 0.00 | 0.13..0.13 | 15.9 | 0 | 0.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `64MiB:500x2000x16777` | 60 | `kept` | `off` | `unset` | `default` | 3 | 0.72 | 0.04 | 0.68..0.72 | 11.7 | 0 | 0.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `256MiB:500x2000x67108` | 60 | `kept` | `off` | `unset` | `default` | 3 | 8.27 | 0.04 | 8.24..8.28 | 4.1 | 0 | 0.00 | 2000/1998 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1024MiB:500x2000x268435` | 60 | `kept` | `off` | `unset` | `default` | 3 | 32.87 | 0.09 | 32.79..32.88 | 4.1 | 0 | 0.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1MiB:500x2000x262` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 0.26 | 0.03 | 0.24..0.27 | 0.5 | 256 | 1.00 | 1998/1625 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `4MiB:500x2000x1048` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 0.45 | 0.01 | 0.44..0.45 | 1.2 | 1,024 | 1.00 | 2000/1709 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `16MiB:500x2000x4194` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 0.86 | 0.02 | 0.85..0.87 | 2.4 | 4,096 | 1.00 | 2000/1998 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `64MiB:500x2000x16777` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 3.47 | 0.19 | 3.39..3.57 | 2.4 | 16,384 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `256MiB:500x2000x67108` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 11.70 | 0.49 | 11.68..12.17 | 2.9 | 65,536 | 1.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1024MiB:500x2000x268435` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 46.79 | 0.38 | 46.72..47.10 | 2.9 | 262,144 | 1.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1MiB:500x2000x262` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 0.26 | 0.02 | 0.25..0.27 | 0.5 | 256 | 1.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `4MiB:500x2000x1048` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 0.47 | 0.02 | 0.46..0.48 | 1.1 | 1,024 | 1.00 | 2000/1625 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `16MiB:500x2000x4194` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 0.98 | 0.03 | 0.96..0.99 | 2.1 | 4,096 | 1.00 | 2000/1689 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `64MiB:500x2000x16777` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 5.26 | 0.29 | 5.13..5.42 | 1.6 | 16,384 | 1.00 | 2000/1999 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `256MiB:500x2000x67108` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 20.53 | 0.21 | 20.51..20.72 | 1.6 | 65,536 | 1.00 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1024MiB:500x2000x268435` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 81.78 | 0.50 | 81.41..81.91 | 1.6 | 262,144 | 1.00 | 2000/1955 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1MiB:500x2000x262` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.25 | 0.03 | 0.24..0.27 | 0.5 | 256 | 1.00 | 2000/1612 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `4MiB:500x2000x1048` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.44 | 0.03 | 0.43..0.47 | 1.2 | 1,024 | 1.00 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `16MiB:500x2000x4194` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.62 | 0.02 | 0.62..0.64 | 3.4 | 1,050 | 0.26 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `64MiB:500x2000x16777` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 3.95 | 0.22 | 3.81..4.03 | 2.1 | 1,072 | 0.07 | 2000/1996 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `256MiB:500x2000x67108` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 11.29 | 0.17 | 11.25..11.43 | 3.0 | 1,150 | 0.02 | 2000/1807 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1024MiB:500x2000x268435` | 32 | `fresh` | `madvise` | `unset` | `default` | 3 | 41.23 | 0.49 | 40.93..41.42 | 3.3 | 1,534 | 0.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1MiB:500x2000x262` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.25 | 0.02 | 0.25..0.27 | 0.5 | 256 | 1.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `4MiB:500x2000x1048` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.47 | 0.03 | 0.46..0.48 | 1.1 | 1,024 | 1.00 | 2000/1674 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `16MiB:500x2000x4194` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.60 | 0.01 | 0.59..0.60 | 3.5 | 1,048 | 0.26 | 2000/1618 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `64MiB:500x2000x16777` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 3.50 | 0.07 | 3.46..3.53 | 2.4 | 1,054 | 0.06 | 2000/1722 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `256MiB:500x2000x67108` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 14.16 | 0.68 | 14.02..14.70 | 2.4 | 1,150 | 0.02 | 2000/1989 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1024MiB:500x2000x268435` | 32 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 54.81 | 0.17 | 54.72..54.89 | 2.5 | 1,534 | 0.01 | 2000/1832 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1MiB:500x2000x262` | 32 | `kept` | `off` | `unset` | `default` | 3 | 0.05 | 0.00 | 0.04..0.05 | 2.8 | 0 | 0.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `4MiB:500x2000x1048` | 32 | `kept` | `off` | `unset` | `default` | 3 | 0.06 | 0.00 | 0.06..0.07 | 8.2 | 0 | 0.00 | 2000/1607 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `16MiB:500x2000x4194` | 32 | `kept` | `off` | `unset` | `default` | 3 | 0.18 | 0.01 | 0.17..0.18 | 11.8 | 0 | 0.00 | 2000/1732 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `64MiB:500x2000x16777` | 32 | `kept` | `off` | `unset` | `default` | 3 | 2.37 | 0.05 | 2.34..2.40 | 3.5 | 0 | 0.00 | 2000/1998 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `256MiB:500x2000x67108` | 32 | `kept` | `off` | `unset` | `default` | 3 | 9.10 | 0.02 | 9.08..9.10 | 3.7 | 0 | 0.00 | 2000/1647 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1024MiB:500x2000x268435` | 32 | `kept` | `off` | `unset` | `default` | 3 | 36.13 | 0.03 | 36.12..36.15 | 3.7 | 0 | 0.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1MiB:500x2000x262` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 0.27 | 0.02 | 0.25..0.28 | 0.5 | 256 | 1.00 | 2000/1591 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `4MiB:500x2000x1048` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 0.39 | 0.06 | 0.37..0.43 | 1.4 | 1,024 | 1.00 | 2000/1771 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `16MiB:500x2000x4194` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 0.98 | 0.05 | 0.95..1.00 | 2.1 | 4,096 | 1.00 | 2000/1998 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `64MiB:500x2000x16777` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 4.39 | 0.74 | 4.28..5.03 | 1.9 | 16,384 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `256MiB:500x2000x67108` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 16.79 | 0.41 | 16.46..16.87 | 2.0 | 65,536 | 1.00 | 2000/1762 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1024MiB:500x2000x268435` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 62.72 | 0.23 | 62.65..62.88 | 2.1 | 262,144 | 1.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1MiB:500x2000x262` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 0.26 | 0.09 | 0.25..0.34 | 0.5 | 256 | 1.00 | 2000/1624 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `4MiB:500x2000x1048` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 0.45 | 0.04 | 0.45..0.48 | 1.2 | 1,024 | 1.00 | 2000/1704 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `16MiB:500x2000x4194` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1.23 | 0.07 | 1.21..1.27 | 1.7 | 4,096 | 1.00 | 2000/1999 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `64MiB:500x2000x16777` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 7.50 | 0.49 | 7.21..7.70 | 1.1 | 16,384 | 1.00 | 2000/1804 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `256MiB:500x2000x67108` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 27.18 | 0.55 | 26.68..27.23 | 1.2 | 65,536 | 1.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1024MiB:500x2000x268435` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 102.77 | 0.83 | 102.67..103.50 | 1.3 | 262,144 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1MiB:500x2000x262` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.26 | 0.05 | 0.23..0.28 | 0.5 | 256 | 1.00 | 2000/1615 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `4MiB:500x2000x1048` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.40 | 0.03 | 0.39..0.42 | 1.3 | 1,024 | 1.00 | 2000/1735 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `16MiB:500x2000x4194` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 1.20 | 0.17 | 1.17..1.34 | 1.8 | 1,040 | 0.25 | 2000/1844 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `64MiB:500x2000x16777` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 5.22 | 0.06 | 5.22..5.28 | 1.6 | 1,054 | 0.06 | 2000/1997 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `256MiB:500x2000x67108` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 16.97 | 0.16 | 16.92..17.08 | 2.0 | 1,150 | 0.02 | 2000/1933 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1024MiB:500x2000x268435` | 16 | `fresh` | `madvise` | `unset` | `default` | 3 | 63.84 | 0.32 | 63.75..64.07 | 2.1 | 1,534 | 0.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1MiB:500x2000x262` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.26 | 0.03 | 0.24..0.27 | 0.5 | 256 | 1.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `4MiB:500x2000x1048` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.45 | 0.02 | 0.45..0.47 | 1.2 | 1,024 | 1.00 | 2000/1747 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `16MiB:500x2000x4194` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 1.21 | 0.04 | 1.18..1.22 | 1.7 | 1,036 | 0.25 | 2000/1992 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `64MiB:500x2000x16777` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 5.71 | 0.18 | 5.54..5.71 | 1.5 | 1,054 | 0.06 | 2000/1927 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `256MiB:500x2000x67108` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 22.08 | 0.10 | 22.03..22.13 | 1.5 | 1,150 | 0.02 | 2000/1798 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1024MiB:500x2000x268435` | 16 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 86.56 | 0.17 | 86.46..86.64 | 1.6 | 1,534 | 0.01 | 2000/1748 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1MiB:500x2000x262` | 16 | `kept` | `off` | `unset` | `default` | 3 | 0.05 | 0.00 | 0.04..0.05 | 2.9 | 0 | 0.00 | 2000/1609 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `4MiB:500x2000x1048` | 16 | `kept` | `off` | `unset` | `default` | 3 | 0.09 | 0.00 | 0.09..0.09 | 5.7 | 0 | 0.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `16MiB:500x2000x4194` | 16 | `kept` | `off` | `unset` | `default` | 3 | 0.31 | 0.09 | 0.26..0.35 | 6.8 | 0 | 0.00 | 2000/1981 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `64MiB:500x2000x16777` | 16 | `kept` | `off` | `unset` | `default` | 3 | 3.78 | 0.01 | 3.77..3.79 | 2.2 | 0 | 0.00 | 2000/1850 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `256MiB:500x2000x67108` | 16 | `kept` | `off` | `unset` | `default` | 3 | 14.23 | 0.03 | 14.22..14.25 | 2.4 | 0 | 0.00 | 2000/1752 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1024MiB:500x2000x268435` | 16 | `kept` | `off` | `unset` | `default` | 3 | 56.70 | 0.04 | 56.69..56.73 | 2.4 | 0 | 0.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1MiB:500x2000x262` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 0.22 | 0.05 | 0.21..0.26 | 0.6 | 256 | 1.00 | 2000/1592 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `4MiB:500x2000x1048` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 0.40 | 0.01 | 0.40..0.41 | 1.3 | 1,024 | 1.00 | 2000/1668 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `16MiB:500x2000x4194` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 1.99 | 0.15 | 1.95..2.10 | 1.1 | 4,096 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `64MiB:500x2000x16777` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 7.45 | 0.06 | 7.42..7.47 | 1.1 | 16,384 | 1.00 | 2000/1916 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `256MiB:500x2000x67108` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 28.10 | 0.33 | 28.10..28.43 | 1.2 | 65,536 | 1.00 | 2000/1999 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1024MiB:500x2000x268435` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 108.76 | 3.99 | 108.14..112.13 | 1.2 | 262,144 | 1.00 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1MiB:500x2000x262` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 0.23 | 0.02 | 0.21..0.23 | 0.6 | 256 | 1.00 | 2000/1608 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `4MiB:500x2000x1048` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 0.44 | 0.10 | 0.44..0.54 | 1.2 | 1,024 | 1.00 | 2000/1659 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `16MiB:500x2000x4194` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2.87 | 0.25 | 2.65..2.89 | 0.7 | 4,096 | 1.00 | 2000/1997 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `64MiB:500x2000x16777` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 11.88 | 0.26 | 11.71..11.97 | 0.7 | 16,384 | 1.00 | 2000/1739 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `256MiB:500x2000x67108` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 44.31 | 0.29 | 44.16..44.45 | 0.8 | 65,536 | 1.00 | 2000/2000 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1024MiB:500x2000x268435` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 172.30 | 0.58 | 171.82..172.41 | 0.8 | 262,144 | 1.00 | 2000/1897 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1MiB:500x2000x262` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.24 | 0.02 | 0.23..0.25 | 0.6 | 256 | 1.00 | 2000/1614 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `4MiB:500x2000x1048` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.44 | 0.08 | 0.42..0.50 | 1.2 | 1,024 | 1.00 | 2000/1606 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `16MiB:500x2000x4194` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 2.70 | 0.34 | 2.62..2.96 | 0.8 | 1,034 | 0.25 | 2000/1952 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `64MiB:500x2000x16777` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 8.22 | 0.20 | 8.14..8.35 | 1.0 | 1,054 | 0.06 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `256MiB:500x2000x67108` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 29.02 | 0.36 | 28.70..29.06 | 1.2 | 1,150 | 0.02 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1024MiB:500x2000x268435` | 8 | `fresh` | `madvise` | `unset` | `default` | 3 | 112.32 | 0.80 | 111.67..112.47 | 1.2 | 1,534 | 0.01 | 2000/1951 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1MiB:500x2000x262` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.24 | 0.03 | 0.22..0.25 | 0.5 | 256 | 1.00 | 2000/1625 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `4MiB:500x2000x1048` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.51 | 0.06 | 0.49..0.55 | 1.0 | 1,024 | 1.00 | 2000/1667 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `16MiB:500x2000x4194` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 2.70 | 0.27 | 2.55..2.82 | 0.8 | 1,030 | 0.25 | 2000/1999 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `64MiB:500x2000x16777` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 10.22 | 0.17 | 10.10..10.27 | 0.8 | 1,054 | 0.06 | 2000/1792 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `256MiB:500x2000x67108` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 39.31 | 0.30 | 39.17..39.48 | 0.8 | 1,150 | 0.02 | 2000/1837 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1024MiB:500x2000x268435` | 8 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 155.00 | 1.00 | 154.93..155.93 | 0.9 | 1,534 | 0.01 | 2000/1644 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1MiB:500x2000x262` | 8 | `kept` | `off` | `unset` | `default` | 3 | 0.05 | 0.00 | 0.05..0.06 | 2.4 | 0 | 0.00 | 2000/1657 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `4MiB:500x2000x1048` | 8 | `kept` | `off` | `unset` | `default` | 3 | 0.18 | 0.02 | 0.17..0.19 | 2.9 | 0 | 0.00 | 2000/1701 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `16MiB:500x2000x4194` | 8 | `kept` | `off` | `unset` | `default` | 3 | 1.60 | 0.05 | 1.58..1.63 | 1.3 | 0 | 0.00 | 2000/1999 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `64MiB:500x2000x16777` | 8 | `kept` | `off` | `unset` | `default` | 3 | 6.50 | 0.03 | 6.49..6.52 | 1.3 | 0 | 0.00 | 2000/1719 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `256MiB:500x2000x67108` | 8 | `kept` | `off` | `unset` | `default` | 3 | 25.55 | 0.15 | 25.49..25.64 | 1.3 | 0 | 0.00 | 2000/1924 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1024MiB:500x2000x268435` | 8 | `kept` | `off` | `unset` | `default` | 3 | 102.35 | 0.65 | 101.87..102.52 | 1.3 | 0 | 0.00 | 2000/1912 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1MiB:500x2000x262` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 0.44 | 0.02 | 0.43..0.45 | 0.3 | 259 | 1.01 | 2000/1798 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `4MiB:500x2000x1048` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 1.89 | 0.04 | 1.88..1.92 | 0.3 | 1,024 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `16MiB:500x2000x4194` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 8.84 | 0.22 | 8.74..8.96 | 0.2 | 4,096 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `64MiB:500x2000x16777` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 35.84 | 1.78 | 35.29..37.07 | 0.2 | 16,384 | 1.00 | 2000/1775 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `256MiB:500x2000x67108` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 141.81 | 3.39 | 140.71..144.10 | 0.2 | 65,536 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_now` | `add` | `1024MiB:500x2000x268435` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 551.46 | 3.82 | 549.30..553.12 | 0.2 | 262,144 | 1.00 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1MiB:500x2000x262` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 0.44 | 0.01 | 0.44..0.45 | 0.3 | 259 | 1.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `4MiB:500x2000x1048` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 1.89 | 0.09 | 1.82..1.91 | 0.3 | 1,024 | 1.00 | 2000/1798 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `16MiB:500x2000x4194` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 8.81 | 0.59 | 8.49..9.08 | 0.2 | 4,096 | 1.00 | 2000/1785 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `64MiB:500x2000x16777` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 35.55 | 2.79 | 34.41..37.20 | 0.2 | 16,384 | 1.00 | 2000/1798 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `256MiB:500x2000x67108` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 141.76 | 7.45 | 137.64..145.09 | 0.2 | 65,536 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch` | `add` | `1024MiB:500x2000x268435` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 541.52 | 14.51 | 537.32..551.83 | 0.2 | 262,144 | 1.00 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1MiB:500x2000x262` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 0.44 | 0.01 | 0.43..0.44 | 0.3 | 259 | 1.01 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `4MiB:500x2000x1048` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 1.84 | 0.08 | 1.81..1.89 | 0.3 | 1,024 | 1.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `16MiB:500x2000x4194` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 4.55 | 0.09 | 4.46..4.55 | 0.5 | 1,030 | 0.25 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `64MiB:500x2000x16777` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 14.34 | 0.18 | 14.16..14.34 | 0.6 | 1,054 | 0.06 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `256MiB:500x2000x67108` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 59.67 | 1.31 | 58.58..59.90 | 0.6 | 1,150 | 0.02 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_madvise` | `add` | `1024MiB:500x2000x268435` | 1 | `fresh` | `madvise` | `unset` | `default` | 3 | 233.87 | 2.02 | 232.78..234.80 | 0.6 | 1,534 | 0.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1MiB:500x2000x262` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 0.43 | 0.00 | 0.43..0.43 | 0.3 | 259 | 1.01 | 2000/1614 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `4MiB:500x2000x1048` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 1.90 | 0.03 | 1.87..1.90 | 0.3 | 1,024 | 1.00 | 2000/1600 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `16MiB:500x2000x4194` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 4.56 | 0.06 | 4.52..4.58 | 0.5 | 1,030 | 0.25 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `64MiB:500x2000x16777` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 14.37 | 0.11 | 14.33..14.44 | 0.6 | 1,054 | 0.06 | 2000/1800 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `256MiB:500x2000x67108` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 59.93 | 0.74 | 59.63..60.38 | 0.6 | 1,150 | 0.02 | 2000/1712 |
| `sweep_add_main` | `main_proto` | `main_add_touch_madvise` | `add` | `1024MiB:500x2000x268435` | 1 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 235.12 | 1.82 | 233.63..235.46 | 0.6 | 1,534 | 0.01 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1MiB:500x2000x262` | 1 | `kept` | `off` | `unset` | `default` | 3 | 0.07 | 0.00 | 0.07..0.07 | 1.8 | 3 | 0.01 | 2000/1796 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `4MiB:500x2000x1048` | 1 | `kept` | `off` | `unset` | `default` | 3 | 0.34 | 0.01 | 0.34..0.34 | 1.5 | 0 | 0.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `16MiB:500x2000x4194` | 1 | `kept` | `off` | `unset` | `default` | 3 | 2.34 | 0.03 | 2.33..2.36 | 0.9 | 0 | 0.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `64MiB:500x2000x16777` | 1 | `kept` | `off` | `unset` | `default` | 3 | 9.35 | 0.19 | 9.31..9.50 | 0.9 | 0 | 0.00 | 2000/1801 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `256MiB:500x2000x67108` | 1 | `kept` | `off` | `unset` | `default` | 3 | 42.27 | 1.11 | 41.93..43.04 | 0.8 | 0 | 0.00 | 2000/1799 |
| `sweep_add_main` | `main_proto` | `main_add_kept` | `add` | `1024MiB:500x2000x268435` | 1 | `kept` | `off` | `unset` | `default` | 3 | 167.86 | 0.36 | 167.78..168.14 | 0.8 | 0 | 0.00 | 2000/1568 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 5.39 | 0.18 | 5.25..5.43 | 97.2 | 5,021 | 19.61 | 2000/1988 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 21.20 | 0.08 | 21.19..21.27 | 98.9 | 19,844 | 19.38 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 75.95 | 1.66 | 74.61..76.27 | 110.4 | 79,612 | 19.44 | 2000/1998 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 324.06 | 3.56 | 323.88..327.45 | 103.5 | 318,325 | 19.43 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 1371.51 | 18.05 | 1371.38..1389.43 | 97.9 | 1,273,619 | 19.43 | 2000/2000 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `off` | `unset` | `default` | 3 | 5680.89 | 22.35 | 5662.48..5684.84 | 94.5 | 5,086,002 | 19.40 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 5.40 | 0.07 | 5.38..5.45 | 97.0 | 5,029 | 19.64 | 1999/1988 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 4.11 | 0.12 | 4.00..4.11 | 509.8 | 1,024 | 1.00 | 2000/1991 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 11.17 | 0.13 | 11.05..11.17 | 750.9 | 4,096 | 1.00 | 2000/1984 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 40.55 | 1.43 | 39.55..40.98 | 827.4 | 16,384 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 156.51 | 6.10 | 151.39..157.50 | 857.5 | 65,536 | 1.00 | 2000/1858 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `touch` | `unset` | `default` | 3 | 603.39 | 7.33 | 596.58..603.92 | 889.8 | 262,144 | 1.00 | 2000/1990 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 5.37 | 0.10 | 5.37..5.47 | 97.6 | 5,019 | 19.61 | 1999/1987 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 21.23 | 0.17 | 21.08..21.25 | 98.7 | 19,881 | 19.41 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 29.42 | 0.63 | 29.09..29.72 | 285.1 | 20,403 | 4.98 | 2000/1988 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 60.24 | 0.55 | 59.85..60.40 | 557.0 | 21,850 | 1.33 | 2000/1988 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 179.18 | 1.34 | 179.08..180.42 | 749.1 | 27,493 | 0.42 | 2000/2000 |
| `sweep_dot_main` | `main_proto` | `main_madvise` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `madvise` | `unset` | `default` | 3 | 663.04 | 3.38 | 660.54..663.92 | 809.7 | 50,389 | 0.19 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 5.47 | 0.98 | 5.39..6.37 | 95.8 | 5,022 | 19.62 | 1999/1997 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 4.11 | 0.15 | 4.01..4.16 | 510.6 | 1,024 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 11.65 | 0.17 | 11.52..11.69 | 719.7 | 1,069 | 0.26 | 2000/1997 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 38.42 | 0.29 | 38.16..38.45 | 873.4 | 1,087 | 0.07 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 142.21 | 1.65 | 140.85..142.51 | 943.8 | 1,150 | 0.02 | 2000/1990 |
| `sweep_dot_main` | `main_proto` | `main_touch_madvise` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `touch+madvise` | `unset` | `default` | 3 | 563.32 | 2.86 | 562.98..565.84 | 953.0 | 1,534 | 0.01 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1MiB:500x2000x262` | 60 | `kept` | `off` | `unset` | `default` | 3 | 0.76 | 0.01 | 0.76..0.77 | 689.6 | 0 | 0.00 | 1999/1988 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `4MiB:500x2000x1048` | 60 | `kept` | `off` | `unset` | `default` | 3 | 3.43 | 0.04 | 3.42..3.46 | 610.9 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `16MiB:500x2000x4194` | 60 | `kept` | `off` | `unset` | `default` | 3 | 9.96 | 0.04 | 9.95..9.99 | 842.6 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `64MiB:500x2000x16777` | 60 | `kept` | `off` | `unset` | `default` | 3 | 36.52 | 0.14 | 36.48..36.63 | 918.9 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `256MiB:500x2000x67108` | 60 | `kept` | `off` | `unset` | `default` | 3 | 140.77 | 2.08 | 139.71..141.79 | 953.5 | 0 | 0.00 | 2000/1891 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1024MiB:500x2000x268435` | 60 | `kept` | `off` | `unset` | `default` | 3 | 557.97 | 5.35 | 555.82..561.17 | 962.2 | 0 | 0.00 | 2000/2000 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `off` | `first` | `default` | 3 | 5.44 | 0.10 | 5.38..5.48 | 96.3 | 5,031 | 19.65 | 1999/1988 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `off` | `first` | `default` | 3 | 21.23 | 0.33 | 21.19..21.52 | 98.7 | 19,921 | 19.45 | 2000/1981 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `off` | `first` | `default` | 3 | 11.18 | 0.05 | 11.16..11.21 | 750.2 | 4,096 | 1.00 | 2000/1992 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `off` | `first` | `default` | 3 | 37.07 | 0.31 | 37.00..37.31 | 905.2 | 16,385 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `off` | `first` | `default` | 3 | 165.47 | 3.06 | 164.79..167.85 | 811.1 | 93,793 | 1.43 | 2000/2000 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `off` | `first` | `default` | 3 | 545.17 | 5.81 | 541.05..546.86 | 984.8 | 262,147 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `off` | `all` | `default` | 3 | 5.33 | 0.25 | 5.24..5.49 | 98.2 | 5,011 | 19.57 | 1999/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `off` | `all` | `default` | 3 | 20.97 | 0.05 | 20.95..21.00 | 100.0 | 19,878 | 19.41 | 2000/1982 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `off` | `all` | `default` | 3 | 10.96 | 0.34 | 10.78..11.12 | 765.3 | 4,096 | 1.00 | 2000/1982 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `off` | `all` | `default` | 3 | 29.34 | 0.04 | 29.31..29.35 | 1143.8 | 16,384 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `off` | `all` | `default` | 3 | 125.69 | 0.88 | 125.41..126.29 | 1067.9 | 93,727 | 1.43 | 2000/1991 |
| `sweep_dot_main` | `main_proto_71` | `main_71_all` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `off` | `all` | `default` | 3 | 393.60 | 2.14 | 392.99..395.12 | 1364.0 | 262,148 | 1.00 | 2000/1990 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1MiB:500x2000x262` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 5.42 | 0.17 | 5.28..5.44 | 96.8 | 5,019 | 19.61 | 1999/1988 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `4MiB:500x2000x1048` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 4.08 | 0.03 | 4.07..4.10 | 513.6 | 1,024 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `16MiB:500x2000x4194` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 11.28 | 1.30 | 11.21..12.51 | 743.4 | 4,096 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `64MiB:500x2000x16777` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 37.61 | 0.53 | 37.31..37.84 | 892.2 | 16,384 | 1.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `256MiB:500x2000x67108` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 141.38 | 1.16 | 140.31..141.47 | 949.3 | 65,536 | 1.00 | 2000/1999 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1024MiB:500x2000x268435` | 60 | `fresh` | `touch` | `first` | `default` | 3 | 550.59 | 3.53 | 548.25..551.78 | 975.1 | 262,144 | 1.00 | 2000/1986 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1MiB:500x2000x262` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 4.28 | 0.06 | 4.25..4.31 | 122.5 | 3,946 | 15.41 | 2000/1990 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `4MiB:500x2000x1048` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 17.48 | 0.61 | 17.25..17.86 | 119.9 | 15,790 | 15.42 | 2000/1998 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `16MiB:500x2000x4194` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 61.88 | 1.67 | 61.33..63.00 | 135.6 | 62,404 | 15.23 | 2000/1988 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `64MiB:500x2000x16777` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 265.40 | 10.23 | 261.86..272.09 | 126.4 | 251,616 | 15.36 | 2000/1800 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `256MiB:500x2000x67108` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 1123.18 | 11.60 | 1114.47..1126.07 | 119.5 | 1,008,189 | 15.38 | 2000/1797 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1024MiB:500x2000x268435` | 32 | `fresh` | `off` | `unset` | `default` | 3 | 4552.53 | 36.45 | 4524.17..4560.62 | 117.9 | 4,021,071 | 15.34 | 2000/2000 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1MiB:500x2000x262` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 4.39 | 0.19 | 4.31..4.50 | 119.3 | 3,948 | 15.42 | 2000/1661 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `4MiB:500x2000x1048` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 4.71 | 0.06 | 4.70..4.76 | 445.3 | 1,024 | 1.00 | 2000/1999 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `16MiB:500x2000x4194` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 15.68 | 0.08 | 15.61..15.69 | 535.0 | 4,097 | 1.00 | 2000/1704 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `64MiB:500x2000x16777` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 58.85 | 0.38 | 58.66..59.04 | 570.2 | 16,384 | 1.00 | 2000/1802 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `256MiB:500x2000x67108` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 232.83 | 1.44 | 232.33..233.77 | 576.5 | 65,536 | 1.00 | 2000/1990 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1024MiB:500x2000x268435` | 32 | `fresh` | `touch` | `unset` | `default` | 3 | 917.48 | 10.38 | 910.39..920.76 | 585.2 | 262,144 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1MiB:500x2000x262` | 32 | `kept` | `off` | `unset` | `default` | 3 | 0.99 | 0.02 | 0.98..1.00 | 527.9 | 0 | 0.00 | 2000/1985 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `4MiB:500x2000x1048` | 32 | `kept` | `off` | `unset` | `default` | 3 | 4.30 | 0.03 | 4.27..4.30 | 487.9 | 0 | 0.00 | 2000/1999 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `16MiB:500x2000x4194` | 32 | `kept` | `off` | `unset` | `default` | 3 | 14.71 | 0.32 | 14.44..14.76 | 570.3 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `64MiB:500x2000x16777` | 32 | `kept` | `off` | `unset` | `default` | 3 | 55.70 | 0.84 | 55.02..55.86 | 602.4 | 0 | 0.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `256MiB:500x2000x67108` | 32 | `kept` | `off` | `unset` | `default` | 3 | 219.99 | 0.68 | 219.89..220.57 | 610.1 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1024MiB:500x2000x268435` | 32 | `kept` | `off` | `unset` | `default` | 3 | 871.60 | 12.04 | 868.68..880.72 | 616.0 | 0 | 0.00 | 2000/1695 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1MiB:500x2000x262` | 32 | `fresh` | `off` | `first` | `default` | 3 | 4.39 | 0.16 | 4.27..4.44 | 119.4 | 3,947 | 15.42 | 2000/1651 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `4MiB:500x2000x1048` | 32 | `fresh` | `off` | `first` | `default` | 3 | 17.68 | 0.24 | 17.55..17.79 | 118.5 | 15,771 | 15.40 | 2000/1839 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `16MiB:500x2000x4194` | 32 | `fresh` | `off` | `first` | `default` | 3 | 15.80 | 0.13 | 15.75..15.88 | 531.0 | 4,097 | 1.00 | 2000/1748 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `64MiB:500x2000x16777` | 32 | `fresh` | `off` | `first` | `default` | 3 | 56.84 | 0.12 | 56.74..56.85 | 590.3 | 16,384 | 1.00 | 2000/1800 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `256MiB:500x2000x67108` | 32 | `fresh` | `off` | `first` | `default` | 3 | 239.39 | 1.35 | 238.63..239.99 | 560.7 | 87,692 | 1.34 | 2000/1870 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1024MiB:500x2000x268435` | 32 | `fresh` | `off` | `first` | `default` | 3 | 868.46 | 9.20 | 864.72..873.92 | 618.2 | 262,153 | 1.00 | 2000/1796 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1MiB:500x2000x262` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 4.43 | 0.26 | 4.21..4.47 | 118.3 | 3,919 | 15.31 | 2000/1657 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `4MiB:500x2000x1048` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 4.67 | 0.04 | 4.65..4.70 | 448.6 | 1,024 | 1.00 | 2000/1721 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `16MiB:500x2000x4194` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 15.57 | 0.16 | 15.54..15.70 | 538.8 | 4,097 | 1.00 | 2000/1987 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `64MiB:500x2000x16777` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 56.24 | 0.76 | 56.03..56.79 | 596.6 | 16,384 | 1.00 | 2000/1997 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `256MiB:500x2000x67108` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 219.25 | 0.38 | 219.15..219.52 | 612.1 | 65,536 | 1.00 | 2000/1722 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1024MiB:500x2000x268435` | 32 | `fresh` | `touch` | `first` | `default` | 3 | 864.12 | 16.48 | 862.86..879.35 | 621.3 | 262,144 | 1.00 | 2000/1803 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1MiB:500x2000x262` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 4.31 | 0.07 | 4.31..4.38 | 121.5 | 3,230 | 12.62 | 2000/1654 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `4MiB:500x2000x1048` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 15.59 | 0.78 | 14.98..15.76 | 134.4 | 13,534 | 13.22 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `16MiB:500x2000x4194` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 58.80 | 1.38 | 58.25..59.63 | 142.7 | 54,142 | 13.22 | 2000/1772 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `64MiB:500x2000x16777` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 252.18 | 9.82 | 248.33..258.15 | 133.1 | 221,918 | 13.54 | 2000/1797 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `256MiB:500x2000x67108` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 1029.56 | 38.68 | 1019.62..1058.30 | 130.4 | 891,463 | 13.60 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1024MiB:500x2000x268435` | 16 | `fresh` | `off` | `unset` | `default` | 3 | 4203.81 | 13.68 | 4191.76..4205.44 | 127.7 | 3,583,718 | 13.67 | 2000/1800 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1MiB:500x2000x262` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 4.38 | 0.10 | 4.35..4.45 | 119.6 | 3,230 | 12.62 | 2000/1766 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `4MiB:500x2000x1048` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 6.58 | 0.04 | 6.57..6.61 | 318.3 | 1,024 | 1.00 | 2000/1708 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `16MiB:500x2000x4194` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 25.65 | 0.10 | 25.61..25.71 | 327.0 | 4,096 | 1.00 | 2000/1599 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `64MiB:500x2000x16777` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 100.13 | 0.36 | 99.92..100.27 | 335.1 | 16,384 | 1.00 | 2000/1700 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `256MiB:500x2000x67108` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 396.89 | 1.67 | 395.37..397.04 | 338.2 | 65,536 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1024MiB:500x2000x268435` | 16 | `fresh` | `touch` | `unset` | `default` | 3 | 1577.16 | 9.96 | 1567.84..1577.79 | 340.4 | 262,144 | 1.00 | 2000/1796 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1MiB:500x2000x262` | 16 | `kept` | `off` | `unset` | `default` | 3 | 2.17 | 0.05 | 2.15..2.20 | 241.3 | 0 | 0.00 | 2000/1738 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `4MiB:500x2000x1048` | 16 | `kept` | `off` | `unset` | `default` | 3 | 6.36 | 0.10 | 6.31..6.41 | 329.3 | 0 | 0.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `16MiB:500x2000x4194` | 16 | `kept` | `off` | `unset` | `default` | 3 | 24.64 | 0.31 | 24.47..24.77 | 340.4 | 0 | 0.00 | 2000/1800 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `64MiB:500x2000x16777` | 16 | `kept` | `off` | `unset` | `default` | 3 | 95.62 | 0.59 | 95.36..95.94 | 350.9 | 0 | 0.00 | 2000/1740 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `256MiB:500x2000x67108` | 16 | `kept` | `off` | `unset` | `default` | 3 | 380.13 | 2.21 | 379.47..381.68 | 353.1 | 0 | 0.00 | 2000/1989 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1024MiB:500x2000x268435` | 16 | `kept` | `off` | `unset` | `default` | 3 | 1522.33 | 12.37 | 1515.59..1527.96 | 352.7 | 0 | 0.00 | 2000/1804 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1MiB:500x2000x262` | 16 | `fresh` | `off` | `first` | `default` | 3 | 4.28 | 0.15 | 4.25..4.40 | 122.3 | 3,195 | 12.48 | 2000/1599 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `4MiB:500x2000x1048` | 16 | `fresh` | `off` | `first` | `default` | 3 | 7.69 | 0.08 | 7.66..7.74 | 272.4 | 1,025 | 1.00 | 2000/1691 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `16MiB:500x2000x4194` | 16 | `fresh` | `off` | `first` | `default` | 3 | 25.77 | 0.91 | 25.39..26.30 | 325.5 | 4,097 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `64MiB:500x2000x16777` | 16 | `fresh` | `off` | `first` | `default` | 3 | 97.36 | 0.45 | 97.08..97.53 | 344.7 | 16,386 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `256MiB:500x2000x67108` | 16 | `fresh` | `off` | `first` | `default` | 3 | 385.11 | 1.82 | 384.52..386.34 | 348.5 | 65,541 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1024MiB:500x2000x268435` | 16 | `fresh` | `off` | `first` | `default` | 3 | 1525.12 | 24.73 | 1521.95..1546.68 | 352.0 | 262,157 | 1.00 | 2000/1990 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1MiB:500x2000x262` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 4.40 | 0.12 | 4.31..4.43 | 119.2 | 3,230 | 12.62 | 2000/1635 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `4MiB:500x2000x1048` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 7.62 | 0.66 | 7.59..8.25 | 275.0 | 1,024 | 1.00 | 2000/1696 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `16MiB:500x2000x4194` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 25.52 | 0.29 | 25.33..25.62 | 328.6 | 4,096 | 1.00 | 2000/1735 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `64MiB:500x2000x16777` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 96.45 | 0.72 | 96.00..96.72 | 347.9 | 16,384 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `256MiB:500x2000x67108` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 381.66 | 1.68 | 380.78..382.46 | 351.7 | 65,536 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1024MiB:500x2000x268435` | 16 | `fresh` | `touch` | `first` | `default` | 3 | 1512.77 | 15.00 | 1511.98..1526.98 | 354.9 | 262,144 | 1.00 | 2000/1776 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1MiB:500x2000x262` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 3.62 | 0.12 | 3.57..3.69 | 144.9 | 875 | 3.42 | 2000/1710 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `4MiB:500x2000x1048` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 13.67 | 0.23 | 13.63..13.86 | 153.4 | 4,823 | 4.71 | 2000/1798 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `16MiB:500x2000x4194` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 52.83 | 0.17 | 52.77..52.94 | 158.8 | 19,583 | 4.78 | 2000/1753 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `64MiB:500x2000x16777` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 211.80 | 0.54 | 211.41..211.96 | 158.4 | 77,725 | 4.74 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `256MiB:500x2000x67108` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 840.19 | 2.55 | 838.88..841.43 | 159.8 | 310,188 | 4.73 | 2000/1684 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1024MiB:500x2000x268435` | 8 | `fresh` | `off` | `unset` | `default` | 3 | 3334.91 | 30.25 | 3323.38..3353.64 | 161.0 | 1,233,871 | 4.71 | 2000/1798 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1MiB:500x2000x262` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 3.60 | 0.08 | 3.58..3.66 | 145.5 | 824 | 3.22 | 2000/1599 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `4MiB:500x2000x1048` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 11.76 | 0.22 | 11.66..11.88 | 178.3 | 1,024 | 1.00 | 2000/1733 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `16MiB:500x2000x4194` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 45.30 | 0.23 | 45.27..45.50 | 185.2 | 4,096 | 1.00 | 2000/1747 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `64MiB:500x2000x16777` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 178.21 | 2.01 | 177.57..179.58 | 188.3 | 16,384 | 1.00 | 2000/1783 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `256MiB:500x2000x67108` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 707.24 | 1.95 | 706.48..708.42 | 189.8 | 65,536 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1024MiB:500x2000x268435` | 8 | `fresh` | `touch` | `unset` | `default` | 3 | 2831.70 | 12.65 | 2819.12..2831.77 | 189.6 | 262,144 | 1.00 | 2000/1795 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1MiB:500x2000x262` | 8 | `kept` | `off` | `unset` | `default` | 3 | 3.28 | 0.04 | 3.24..3.28 | 159.9 | 0 | 0.00 | 2000/1629 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `4MiB:500x2000x1048` | 8 | `kept` | `off` | `unset` | `default` | 3 | 11.22 | 0.14 | 11.14..11.28 | 186.8 | 0 | 0.00 | 2000/1800 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `16MiB:500x2000x4194` | 8 | `kept` | `off` | `unset` | `default` | 3 | 43.95 | 0.44 | 43.70..44.14 | 190.8 | 0 | 0.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `64MiB:500x2000x16777` | 8 | `kept` | `off` | `unset` | `default` | 3 | 172.80 | 0.59 | 172.21..172.80 | 194.2 | 0 | 0.00 | 2000/1734 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `256MiB:500x2000x67108` | 8 | `kept` | `off` | `unset` | `default` | 3 | 689.42 | 2.25 | 687.38..689.63 | 194.7 | 0 | 0.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1024MiB:500x2000x268435` | 8 | `kept` | `off` | `unset` | `default` | 3 | 2756.66 | 20.55 | 2755.93..2776.47 | 194.8 | 0 | 0.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1MiB:500x2000x262` | 8 | `fresh` | `off` | `first` | `default` | 3 | 3.69 | 0.06 | 3.63..3.69 | 142.2 | 813 | 3.18 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `4MiB:500x2000x1048` | 8 | `fresh` | `off` | `first` | `default` | 3 | 12.45 | 0.10 | 12.44..12.54 | 168.4 | 1,025 | 1.00 | 2000/1753 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `16MiB:500x2000x4194` | 8 | `fresh` | `off` | `first` | `default` | 3 | 45.03 | 0.32 | 44.83..45.15 | 186.3 | 4,097 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `64MiB:500x2000x16777` | 8 | `fresh` | `off` | `first` | `default` | 3 | 174.02 | 0.32 | 173.83..174.15 | 192.8 | 16,386 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `256MiB:500x2000x67108` | 8 | `fresh` | `off` | `first` | `default` | 3 | 692.58 | 2.08 | 691.34..693.42 | 193.8 | 65,544 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1024MiB:500x2000x268435` | 8 | `fresh` | `off` | `first` | `default` | 3 | 2759.00 | 4.89 | 2754.57..2759.45 | 194.6 | 262,171 | 1.00 | 2000/1798 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1MiB:500x2000x262` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 3.62 | 0.03 | 3.59..3.62 | 144.9 | 839 | 3.28 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `4MiB:500x2000x1048` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 12.49 | 0.12 | 12.41..12.53 | 167.8 | 1,024 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `16MiB:500x2000x4194` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 44.92 | 0.07 | 44.91..44.98 | 186.8 | 4,096 | 1.00 | 2000/1776 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `64MiB:500x2000x16777` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 174.41 | 1.06 | 173.77..174.83 | 192.4 | 16,384 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `256MiB:500x2000x67108` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 692.26 | 0.52 | 691.93..692.45 | 193.9 | 65,536 | 1.00 | 2000/1800 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1024MiB:500x2000x268435` | 8 | `fresh` | `touch` | `first` | `default` | 3 | 2759.91 | 23.46 | 2758.23..2781.69 | 194.5 | 262,144 | 1.00 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `1MiB:500x2000x262` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 24.25 | 0.05 | 24.23..24.28 | 21.6 | 946 | 3.69 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `4MiB:500x2000x1048` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 81.72 | 0.18 | 81.54..81.73 | 25.6 | 1,639 | 1.60 | 2000/1600 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `16MiB:500x2000x4194` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 331.36 | 0.77 | 330.81..331.58 | 25.3 | 4,618 | 1.13 | 2000/1600 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `64MiB:500x2000x16777` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 1317.67 | 13.86 | 1313.02..1326.88 | 25.5 | 17,067 | 1.04 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_now` | `dot` | `256MiB:500x2000x67108` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 5242.79 | 27.78 | 5228.03..5255.81 | 25.6 | 66,130 | 1.01 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `1MiB:500x2000x262` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 24.31 | 0.07 | 24.24..24.32 | 21.6 | 946 | 3.69 | 2000/1600 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `4MiB:500x2000x1048` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 81.81 | 0.40 | 81.67..82.08 | 25.6 | 1,639 | 1.60 | 2000/1599 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `16MiB:500x2000x4194` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 330.51 | 0.58 | 330.22..330.81 | 25.4 | 4,618 | 1.13 | 2000/1600 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `64MiB:500x2000x16777` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 1313.39 | 4.04 | 1312.87..1316.91 | 25.6 | 17,067 | 1.04 | 2000/1600 |
| `sweep_dot_main` | `main_proto` | `main_touched_first` | `dot` | `256MiB:500x2000x67108` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 5237.28 | 19.05 | 5227.30..5246.35 | 25.6 | 66,130 | 1.01 | 2000/1599 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `1MiB:500x2000x262` | 1 | `kept` | `off` | `unset` | `default` | 3 | 24.14 | 0.29 | 23.88..24.18 | 21.7 | 942 | 3.68 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `4MiB:500x2000x1048` | 1 | `kept` | `off` | `unset` | `default` | 3 | 81.62 | 1.38 | 80.50..81.88 | 25.7 | 1,638 | 1.60 | 2000/1748 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `16MiB:500x2000x4194` | 1 | `kept` | `off` | `unset` | `default` | 3 | 330.30 | 5.83 | 325.60..331.43 | 25.4 | 4,618 | 1.13 | 2000/1799 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `64MiB:500x2000x16777` | 1 | `kept` | `off` | `unset` | `default` | 3 | 1315.30 | 4.68 | 1312.38..1317.07 | 25.5 | 17,066 | 1.04 | 2000/1993 |
| `sweep_dot_main` | `main_proto` | `main_touched_output` | `dot` | `256MiB:500x2000x67108` | 1 | `kept` | `off` | `unset` | `default` | 3 | 5242.06 | 27.69 | 5237.90..5265.60 | 25.6 | 66,129 | 1.01 | 2000/1600 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `1MiB:500x2000x262` | 1 | `fresh` | `off` | `first` | `default` | 3 | 24.16 | 0.02 | 24.14..24.17 | 21.7 | 942 | 3.68 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `4MiB:500x2000x1048` | 1 | `fresh` | `off` | `first` | `default` | 3 | 81.76 | 0.41 | 81.45..81.86 | 25.6 | 1,639 | 1.60 | 2000/1782 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `16MiB:500x2000x4194` | 1 | `fresh` | `off` | `first` | `default` | 3 | 330.63 | 1.42 | 330.11..331.53 | 25.4 | 4,618 | 1.13 | 2000/1648 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `64MiB:500x2000x16777` | 1 | `fresh` | `off` | `first` | `default` | 3 | 1319.67 | 4.79 | 1318.54..1323.33 | 25.4 | 17,067 | 1.04 | 2000/1757 |
| `sweep_dot_main` | `main_proto_71` | `main_71_first` | `dot` | `256MiB:500x2000x67108` | 1 | `fresh` | `off` | `first` | `default` | 3 | 5249.85 | 31.39 | 5224.98..5256.38 | 25.6 | 66,130 | 1.01 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `1MiB:500x2000x262` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 24.29 | 0.06 | 24.26..24.33 | 21.6 | 941 | 3.68 | 2000/1755 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `4MiB:500x2000x1048` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 81.74 | 0.31 | 81.71..82.03 | 25.6 | 1,639 | 1.60 | 2000/1600 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `16MiB:500x2000x4194` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 330.85 | 1.74 | 330.12..331.86 | 25.4 | 4,618 | 1.13 | 2000/1738 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `64MiB:500x2000x16777` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 1316.21 | 6.82 | 1313.38..1320.20 | 25.5 | 17,067 | 1.04 | 2000/1799 |
| `sweep_dot_main` | `main_proto_71` | `main_both_first` | `dot` | `256MiB:500x2000x67108` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 5242.97 | 15.87 | 5233.55..5249.42 | 25.6 | 66,130 | 1.01 | 2000/1600 |
| `hero_3517_main` | `main_base` | `main_base` | `dot` | `500x2000x250000` | 1 | `fresh` | `unset` | `unset` | `default` | 3 | 19351.17 | 42.86 | 19351.13..19393.99 | 25.8 | 244,889 | 1.00 | 2000/1799 |
| `hero_3517_main` | `main_proto` | `main_now` | `dot` | `500x2000x250000` | 1 | `fresh` | `off` | `unset` | `default` | 3 | 19332.85 | 33.00 | 19323.88..19356.88 | 25.9 | 244,890 | 1.00 | 2000/1799 |
| `hero_3517_main` | `main_proto` | `main_touched_first` | `dot` | `500x2000x250000` | 1 | `fresh` | `touch` | `unset` | `default` | 3 | 19326.61 | 24.50 | 19321.99..19346.49 | 25.9 | 244,891 | 1.00 | 2000/1600 |
| `hero_3517_main` | `main_proto` | `main_touched_output` | `dot` | `500x2000x250000` | 1 | `kept` | `off` | `unset` | `default` | 3 | 19349.08 | 14.76 | 19338.16..19352.92 | 25.8 | 244,892 | 1.00 | 2000/1788 |
| `hero_3517_main` | `main_proto_71` | `main_71_first` | `dot` | `500x2000x250000` | 1 | `fresh` | `off` | `first` | `default` | 3 | 19357.26 | 9.21 | 19349.55..19358.76 | 25.8 | 244,890 | 1.00 | 2000/2000 |
| `hero_3517_main` | `main_proto_71` | `main_71_all` | `dot` | `500x2000x250000` | 1 | `fresh` | `off` | `all` | `default` | 3 | 19383.12 | 44.74 | 19351.16..19395.90 | 25.8 | 244,890 | 1.00 | 2000/1747 |
| `hero_3517_main` | `main_proto_71` | `main_both_first` | `dot` | `500x2000x250000` | 1 | `fresh` | `touch` | `first` | `default` | 3 | 19385.80 | 26.81 | 19371.61..19398.42 | 25.8 | 244,890 | 1.00 | 2000/1799 |

## Complete Grouped Summary (`gemm71_rows.tsv`: 105 groups)

| suite | arm | shape (MxKxN) | T | mode | strips | n | med_ms | iqr_ms | min..max ms | GF/s | med_faults | flt/page | MHz med/min |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm71_fresh` | `baseline` | `500x64x250000` | 60 | `fresh` | `unset` | 3 | 68.93 | 3.70 | 65.26..68.96 | 232.1 | 244,592 | 1.00 | 1998/1677 |
| `gemm71_fresh` | `strips_all` | `500x64x250000` | 60 | `fresh` | `all` | 3 | 72.15 | 2.86 | 70.31..73.17 | 221.8 | 244,594 | 1.00 | 1998/1808 |
| `gemm71_fresh` | `strips_first` | `500x64x250000` | 60 | `fresh` | `first` | 3 | 69.28 | 4.56 | 68.78..73.34 | 230.9 | 244,593 | 1.00 | 1999/1774 |
| `gemm71_fresh` | `populate` | `500x64x250000` | 60 | `populate` | `unset` | 3 | 377.45 | 3.69 | 375.07..378.76 | 42.4 | 244,593 | 1.00 | 1998/1613 |
| `gemm71_fresh` | `touched` | `500x64x250000` | 60 | `touched` | `unset` | 3 | 25.24 | 0.87 | 25.19..26.06 | 633.9 | 451 | 0.00 | 1998/1762 |
| `gemm71_fresh` | `baseline` | `500x64x250000` | 8 | `fresh` | `unset` | 3 | 193.25 | 3.45 | 190.48..193.93 | 82.8 | 244,614 | 1.00 | 1999/1646 |
| `gemm71_fresh` | `strips_all` | `500x64x250000` | 8 | `fresh` | `all` | 3 | 194.29 | 2.49 | 191.84..194.33 | 82.3 | 244,607 | 1.00 | 1999/1843 |
| `gemm71_fresh` | `strips_first` | `500x64x250000` | 8 | `fresh` | `first` | 3 | 193.07 | 3.66 | 190.05..193.71 | 82.9 | 244,610 | 1.00 | 1999/1681 |
| `gemm71_fresh` | `populate` | `500x64x250000` | 8 | `populate` | `unset` | 3 | 421.75 | 23.52 | 409.47..432.99 | 37.9 | 244,593 | 1.00 | 1999/1819 |
| `gemm71_fresh` | `touched` | `500x64x250000` | 8 | `touched` | `unset` | 3 | 90.50 | 0.41 | 90.11..90.52 | 176.8 | 451 | 0.00 | 1998/1739 |
| `gemm71_fresh` | `baseline` | `500x65x250000` | 60 | `fresh` | `unset` | 3 | 4617.28 | 29.66 | 4598.99..4628.65 | 3.5 | 4,744,245 | 19.43 | 1998/1990 |
| `gemm71_fresh` | `strips_all` | `500x65x250000` | 60 | `fresh` | `all` | 3 | 70.16 | 5.55 | 70.00..75.55 | 231.6 | 244,594 | 1.00 | 1999/1702 |
| `gemm71_fresh` | `strips_first` | `500x65x250000` | 60 | `fresh` | `first` | 3 | 71.69 | 2.13 | 70.65..72.78 | 226.7 | 244,593 | 1.00 | 1997/1807 |
| `gemm71_fresh` | `populate` | `500x65x250000` | 60 | `populate` | `unset` | 3 | 406.56 | 33.24 | 388.37..421.61 | 40.0 | 244,602 | 1.00 | 1999/1820 |
| `gemm71_fresh` | `touched` | `500x65x250000` | 60 | `touched` | `unset` | 3 | 53.68 | 0.81 | 53.00..53.81 | 302.7 | 458 | 0.00 | 1998/1647 |
| `gemm71_fresh` | `baseline` | `500x65x250000` | 32 | `fresh` | `unset` | 3 | 3702.10 | 91.27 | 3614.59..3705.86 | 4.4 | 3,859,865 | 15.81 | 1998/1617 |
| `gemm71_fresh` | `strips_all` | `500x65x250000` | 32 | `fresh` | `all` | 3 | 90.49 | 1.99 | 88.58..90.57 | 179.6 | 244,594 | 1.00 | 1998/1517 |
| `gemm71_fresh` | `strips_first` | `500x65x250000` | 32 | `fresh` | `first` | 3 | 91.71 | 3.01 | 89.42..92.43 | 177.2 | 244,594 | 1.00 | 1999/1804 |
| `gemm71_fresh` | `populate` | `500x65x250000` | 32 | `populate` | `unset` | 3 | 432.83 | 30.83 | 403.96..434.79 | 37.5 | 244,597 | 1.00 | 1999/1616 |
| `gemm71_fresh` | `touched` | `500x65x250000` | 32 | `touched` | `unset` | 3 | 62.05 | 8.55 | 61.25..69.80 | 261.9 | 456 | 0.00 | 1998/1848 |
| `gemm71_fresh` | `baseline` | `500x65x250000` | 16 | `fresh` | `unset` | 3 | 3689.48 | 126.29 | 3584.88..3711.17 | 4.4 | 3,739,476 | 15.32 | 1999/1600 |
| `gemm71_fresh` | `strips_all` | `500x65x250000` | 16 | `fresh` | `all` | 3 | 126.54 | 3.81 | 124.52..128.33 | 128.4 | 244,605 | 1.00 | 1999/1702 |
| `gemm71_fresh` | `strips_first` | `500x65x250000` | 16 | `fresh` | `first` | 3 | 126.82 | 1.72 | 126.27..127.99 | 128.1 | 244,604 | 1.00 | 1999/1593 |
| `gemm71_fresh` | `populate` | `500x65x250000` | 16 | `populate` | `unset` | 3 | 445.90 | 15.80 | 430.19..445.99 | 36.4 | 244,596 | 1.00 | 1998/1596 |
| `gemm71_fresh` | `touched` | `500x65x250000` | 16 | `touched` | `unset` | 3 | 91.41 | 3.24 | 89.39..92.63 | 177.8 | 454 | 0.00 | 1999/1674 |
| `gemm71_fresh` | `baseline` | `500x65x250000` | 8 | `fresh` | `unset` | 3 | 1704.73 | 41.12 | 1680.50..1721.62 | 9.5 | 1,743,923 | 7.14 | 1998/1783 |
| `gemm71_fresh` | `strips_all` | `500x65x250000` | 8 | `fresh` | `all` | 3 | 192.63 | 5.34 | 191.46..196.80 | 84.4 | 244,607 | 1.00 | 1999/1601 |
| `gemm71_fresh` | `strips_first` | `500x65x250000` | 8 | `fresh` | `first` | 3 | 196.44 | 1.95 | 194.65..196.60 | 82.7 | 244,606 | 1.00 | 1999/1633 |
| `gemm71_fresh` | `populate` | `500x65x250000` | 8 | `populate` | `unset` | 3 | 510.62 | 38.31 | 478.98..517.29 | 31.8 | 244,596 | 1.00 | 1998/1829 |
| `gemm71_fresh` | `touched` | `500x65x250000` | 8 | `touched` | `unset` | 3 | 149.40 | 1.09 | 149.00..150.09 | 108.8 | 454 | 0.00 | 1998/1638 |
| `gemm71_fresh` | `baseline` | `500x2000x250000` | 60 | `fresh` | `unset` | 3 | 5159.36 | 56.03 | 5109.06..5165.09 | 96.9 | 4,701,527 | 19.26 | 1998/1813 |
| `gemm71_fresh` | `strips_all` | `500x2000x250000` | 60 | `fresh` | `all` | 3 | 381.94 | 16.08 | 376.13..392.21 | 1309.1 | 245,018 | 1.00 | 1997/1592 |
| `gemm71_fresh` | `strips_first` | `500x2000x250000` | 60 | `fresh` | `first` | 3 | 523.48 | 9.17 | 518.77..527.94 | 955.1 | 245,019 | 1.00 | 1998/1625 |
| `gemm71_fresh` | `populate` | `500x2000x250000` | 60 | `populate` | `unset` | 3 | 871.52 | 29.75 | 850.68..880.43 | 573.7 | 245,020 | 1.00 | 1997/1564 |
| `gemm71_fresh` | `touched` | `500x2000x250000` | 60 | `touched` | `unset` | 3 | 546.66 | 28.69 | 534.81..563.50 | 914.6 | 882 | 0.00 | 1998/1645 |
| `gemm71_fresh` | `baseline` | `500x2000x250000` | 32 | `fresh` | `unset` | 3 | 4313.58 | 25.31 | 4303.89..4329.20 | 115.9 | 3,747,578 | 15.35 | 1999/1604 |
| `gemm71_fresh` | `strips_all` | `500x2000x250000` | 32 | `fresh` | `all` | 3 | 613.33 | 11.04 | 606.61..617.65 | 815.2 | 245,019 | 1.00 | 1998/1714 |
| `gemm71_fresh` | `strips_first` | `500x2000x250000` | 32 | `fresh` | `first` | 3 | 774.80 | 22.56 | 774.03..796.59 | 645.3 | 245,021 | 1.00 | 1998/1699 |
| `gemm71_fresh` | `populate` | `500x2000x250000` | 32 | `populate` | `unset` | 3 | 1117.36 | 5.33 | 1114.10..1119.43 | 447.5 | 245,019 | 1.00 | 1998/1641 |
| `gemm71_fresh` | `touched` | `500x2000x250000` | 32 | `touched` | `unset` | 3 | 786.61 | 13.01 | 783.75..796.76 | 635.6 | 876 | 0.00 | 1999/1698 |
| `gemm71_fresh` | `baseline` | `500x2000x250000` | 16 | `fresh` | `unset` | 3 | 4542.28 | 227.72 | 4414.26..4641.98 | 110.1 | 3,433,457 | 14.06 | 1999/1613 |
| `gemm71_fresh` | `strips_all` | `500x2000x250000` | 16 | `fresh` | `all` | 3 | 1164.34 | 8.60 | 1157.53..1166.13 | 429.4 | 245,023 | 1.00 | 1998/1682 |
| `gemm71_fresh` | `strips_first` | `500x2000x250000` | 16 | `fresh` | `first` | 3 | 1396.14 | 12.05 | 1389.57..1401.62 | 358.1 | 245,023 | 1.00 | 1999/1702 |
| `gemm71_fresh` | `populate` | `500x2000x250000` | 16 | `populate` | `unset` | 3 | 1717.39 | 4.40 | 1716.83..1721.23 | 291.1 | 245,017 | 1.00 | 1998/1602 |
| `gemm71_fresh` | `touched` | `500x2000x250000` | 16 | `touched` | `unset` | 3 | 1392.29 | 5.90 | 1390.17..1396.07 | 359.1 | 878 | 0.00 | 1999/1706 |
| `gemm71_touched` | `baseline` | `2000x2000x2000` | 60 | `touched` | `baseline` | 3 | 38.09 | 6.94 | 32.50..39.44 | 420.1 | 2,376 | 0.30 | 1999/1715 |
| `gemm71_touched` | `strips_all` | `2000x2000x2000` | 60 | `touched` | `all` | 3 | 34.54 | 2.02 | 32.64..34.66 | 463.2 | 2,378 | 0.30 | 1997/1844 |
| `gemm71_touched` | `strips_first` | `2000x2000x2000` | 60 | `touched` | `first` | 3 | 39.06 | 60.11 | 35.66..95.77 | 409.6 | 2,374 | 0.30 | 1998/1808 |
| `gemm71_touched` | `baseline` | `2000x2000x2000` | 32 | `touched` | `baseline` | 3 | 30.68 | 11.05 | 30.32..41.37 | 521.5 | 2,374 | 0.30 | 1998/1610 |
| `gemm71_touched` | `strips_all` | `2000x2000x2000` | 32 | `touched` | `all` | 3 | 31.15 | 4.06 | 31.12..35.18 | 513.6 | 2,377 | 0.30 | 1998/1628 |
| `gemm71_touched` | `strips_first` | `2000x2000x2000` | 32 | `touched` | `first` | 3 | 31.34 | 7.14 | 30.73..37.87 | 510.5 | 2,374 | 0.30 | 1998/1620 |
| `gemm71_touched` | `baseline` | `2000x2000x2000` | 16 | `touched` | `baseline` | 3 | 49.65 | 1.31 | 48.50..49.81 | 322.3 | 2,373 | 0.30 | 1998/1600 |
| `gemm71_touched` | `strips_all` | `2000x2000x2000` | 16 | `touched` | `all` | 3 | 55.34 | 2.75 | 54.81..57.56 | 289.1 | 2,374 | 0.30 | 1999/1677 |
| `gemm71_touched` | `strips_first` | `2000x2000x2000` | 16 | `touched` | `first` | 3 | 53.93 | 1.54 | 53.11..54.65 | 296.7 | 2,373 | 0.30 | 1998/1600 |
| `gemm71_touched` | `baseline` | `2000x2000x2000` | 8 | `touched` | `baseline` | 3 | 90.31 | 0.76 | 89.60..90.36 | 177.2 | 2,373 | 0.30 | 1998/1622 |
| `gemm71_touched` | `strips_all` | `2000x2000x2000` | 8 | `touched` | `all` | 3 | 91.77 | 0.75 | 91.34..92.09 | 174.3 | 2,373 | 0.30 | 1997/1644 |
| `gemm71_touched` | `strips_first` | `2000x2000x2000` | 8 | `touched` | `first` | 3 | 93.49 | 1.45 | 92.28..93.73 | 171.1 | 2,373 | 0.30 | 1998/1600 |
| `gemm71_touched` | `baseline` | `2000x2000x2000` | 1 | `touched` | `baseline` | 3 | 618.34 | 11.26 | 610.35..621.61 | 25.9 | 2,014 | 0.26 | 2000/1685 |
| `gemm71_touched` | `strips_all` | `2000x2000x2000` | 1 | `touched` | `all` | 3 | 620.54 | 2.71 | 620.44..623.15 | 25.8 | 2,014 | 0.26 | 2000/1684 |
| `gemm71_touched` | `strips_first` | `2000x2000x2000` | 1 | `touched` | `first` | 3 | 620.47 | 1.72 | 619.34..621.06 | 25.8 | 2,014 | 0.26 | 2000/1620 |
| `gemm71_touched` | `baseline` | `62500x2000x500` | 60 | `touched` | `baseline` | 3 | 422.70 | 4.02 | 419.15..423.17 | 295.7 | 376 | 0.01 | 1998/1955 |
| `gemm71_touched` | `strips_all` | `62500x2000x500` | 60 | `touched` | `all` | 3 | 422.26 | 7.26 | 421.38..428.64 | 296.0 | 378 | 0.01 | 1998/1861 |
| `gemm71_touched` | `strips_first` | `62500x2000x500` | 60 | `touched` | `first` | 3 | 424.63 | 8.87 | 418.27..427.14 | 294.4 | 380 | 0.01 | 1998/1986 |
| `gemm71_touched` | `baseline` | `62500x2000x500` | 32 | `touched` | `baseline` | 3 | 353.41 | 35.52 | 335.27..370.79 | 353.7 | 62,878 | 1.03 | 1998/1615 |
| `gemm71_touched` | `strips_all` | `62500x2000x500` | 32 | `touched` | `all` | 3 | 359.15 | 20.61 | 345.28..365.89 | 348.0 | 62,874 | 1.03 | 1999/1629 |
| `gemm71_touched` | `strips_first` | `62500x2000x500` | 32 | `touched` | `first` | 3 | 355.18 | 7.30 | 350.57..357.87 | 351.9 | 62,876 | 1.03 | 1998/1632 |
| `gemm71_touched` | `baseline` | `62500x2000x500` | 16 | `touched` | `baseline` | 3 | 441.60 | 10.91 | 435.13..446.04 | 283.1 | 62,874 | 1.03 | 1998/1646 |
| `gemm71_touched` | `strips_all` | `62500x2000x500` | 16 | `touched` | `all` | 3 | 456.77 | 19.03 | 442.22..461.25 | 273.7 | 62,875 | 1.03 | 1998/1815 |
| `gemm71_touched` | `strips_first` | `62500x2000x500` | 16 | `touched` | `first` | 3 | 445.37 | 5.24 | 440.34..445.58 | 280.7 | 62,874 | 1.03 | 1999/1838 |
| `gemm71_touched` | `baseline` | `62500x2000x500` | 8 | `touched` | `baseline` | 3 | 803.11 | 17.96 | 786.36..804.32 | 155.6 | 62,874 | 1.03 | 1999/1793 |
| `gemm71_touched` | `strips_all` | `62500x2000x500` | 8 | `touched` | `all` | 3 | 1042.58 | 17.21 | 1038.07..1055.28 | 119.9 | 62,875 | 1.03 | 1998/1799 |
| `gemm71_touched` | `strips_first` | `62500x2000x500` | 8 | `touched` | `first` | 3 | 956.13 | 9.07 | 948.49..957.56 | 130.7 | 62,875 | 1.03 | 1998/1863 |
| `gemm71_touched` | `baseline` | `62500x2000x500` | 1 | `touched` | `baseline` | 3 | 4776.14 | 49.45 | 4758.97..4808.42 | 26.2 | 32,783 | 0.54 | 2000/1734 |
| `gemm71_touched` | `strips_all` | `62500x2000x500` | 1 | `touched` | `all` | 3 | 4775.22 | 20.39 | 4763.63..4784.02 | 26.2 | 32,782 | 0.54 | 2000/1799 |
| `gemm71_touched` | `strips_first` | `62500x2000x500` | 1 | `touched` | `first` | 3 | 4781.94 | 29.49 | 4764.44..4793.93 | 26.1 | 32,782 | 0.54 | 2000/1730 |
| `gemm71_touched` | `baseline` | `500x2000x62500` | 60 | `touched` | `baseline` | 3 | 159.92 | 18.28 | 143.82..162.10 | 781.6 | 883 | 0.01 | 1998/1990 |
| `gemm71_touched` | `strips_all` | `500x2000x62500` | 60 | `touched` | `all` | 3 | 109.78 | 8.15 | 101.80..109.95 | 1138.6 | 877 | 0.01 | 1998/1987 |
| `gemm71_touched` | `strips_first` | `500x2000x62500` | 60 | `touched` | `first` | 3 | 141.62 | 7.68 | 137.64..145.32 | 882.6 | 877 | 0.01 | 1998/1990 |
| `gemm71_touched` | `baseline` | `500x2000x62500` | 32 | `touched` | `baseline` | 3 | 204.39 | 9.00 | 201.97..210.97 | 611.6 | 878 | 0.01 | 1998/1615 |
| `gemm71_touched` | `strips_all` | `500x2000x62500` | 32 | `touched` | `all` | 3 | 147.29 | 1.06 | 147.09..148.15 | 848.7 | 876 | 0.01 | 1998/1649 |
| `gemm71_touched` | `strips_first` | `500x2000x62500` | 32 | `touched` | `first` | 3 | 195.18 | 4.25 | 193.02..197.27 | 640.4 | 876 | 0.01 | 1998/1658 |
| `gemm71_touched` | `baseline` | `500x2000x62500` | 16 | `touched` | `baseline` | 3 | 350.52 | 2.58 | 348.62..351.20 | 356.6 | 877 | 0.01 | 1998/1753 |
| `gemm71_touched` | `strips_all` | `500x2000x62500` | 16 | `touched` | `all` | 3 | 279.56 | 0.59 | 279.41..280.00 | 447.1 | 876 | 0.01 | 1997/1834 |
| `gemm71_touched` | `strips_first` | `500x2000x62500` | 16 | `touched` | `first` | 3 | 337.80 | 4.93 | 335.45..340.38 | 370.0 | 876 | 0.01 | 1997/1514 |
| `gemm71_touched` | `baseline` | `500x2000x62500` | 8 | `touched` | `baseline` | 3 | 657.93 | 2.89 | 657.84..660.73 | 190.0 | 877 | 0.01 | 1998/1800 |
| `gemm71_touched` | `strips_all` | `500x2000x62500` | 8 | `touched` | `all` | 3 | 548.07 | 0.89 | 547.75..548.64 | 228.1 | 876 | 0.01 | 1998/1764 |
| `gemm71_touched` | `strips_first` | `500x2000x62500` | 8 | `touched` | `first` | 3 | 635.92 | 2.91 | 634.93..637.84 | 196.6 | 876 | 0.01 | 1999/1718 |
| `gemm71_touched` | `baseline` | `500x2000x62500` | 1 | `touched` | `baseline` | 3 | 4808.75 | 31.20 | 4778.03..4809.23 | 26.0 | 514 | 0.01 | 2000/1703 |
| `gemm71_touched` | `strips_all` | `500x2000x62500` | 1 | `touched` | `all` | 3 | 4783.25 | 5.00 | 4780.64..4785.64 | 26.1 | 514 | 0.01 | 2000/1728 |
| `gemm71_touched` | `strips_first` | `500x2000x62500` | 1 | `touched` | `first` | 3 | 4773.62 | 26.84 | 4771.20..4798.04 | 26.2 | 514 | 0.01 | 2000/1794 |
| `gemm71_touched` | `baseline` | `500x2000x250000` | 60 | `touched` | `baseline` | 3 | 537.32 | 35.34 | 514.08..549.42 | 930.5 | 884 | 0.00 | 1999/1941 |
| `gemm71_touched` | `strips_all` | `500x2000x250000` | 60 | `touched` | `all` | 3 | 346.68 | 26.47 | 339.43..365.90 | 1442.2 | 877 | 0.00 | 1996/1600 |
| `gemm71_touched` | `strips_first` | `500x2000x250000` | 60 | `touched` | `first` | 3 | 484.07 | 15.23 | 475.97..491.20 | 1032.9 | 883 | 0.00 | 1998/1630 |
| `gemm71_touched` | `baseline` | `500x2000x250000` | 32 | `touched` | `baseline` | 3 | 793.87 | 7.00 | 792.63..799.63 | 629.8 | 878 | 0.00 | 1999/1595 |
| `gemm71_touched` | `strips_all` | `500x2000x250000` | 32 | `touched` | `all` | 3 | 566.48 | 5.49 | 566.38..571.87 | 882.6 | 878 | 0.00 | 1999/1896 |
| `gemm71_touched` | `strips_first` | `500x2000x250000` | 32 | `touched` | `first` | 3 | 743.08 | 5.79 | 738.62..744.41 | 672.9 | 878 | 0.00 | 1998/1644 |
| `gemm71_touched` | `baseline` | `500x2000x250000` | 16 | `touched` | `baseline` | 3 | 1396.57 | 2.96 | 1393.90..1396.86 | 358.0 | 877 | 0.00 | 1998/1667 |
| `gemm71_touched` | `strips_all` | `500x2000x250000` | 16 | `touched` | `all` | 3 | 1099.08 | 3.60 | 1098.39..1101.99 | 454.9 | 877 | 0.00 | 1999/1713 |
| `gemm71_touched` | `strips_first` | `500x2000x250000` | 16 | `touched` | `first` | 3 | 1334.41 | 3.79 | 1333.40..1337.19 | 374.7 | 876 | 0.00 | 1998/1706 |
| `gemm71_touched` | `baseline` | `500x2000x250000` | 8 | `touched` | `baseline` | 3 | 2631.42 | 2.44 | 2630.00..2632.44 | 190.0 | 876 | 0.00 | 1999/1718 |
| `gemm71_touched` | `strips_all` | `500x2000x250000` | 8 | `touched` | `all` | 3 | 2173.12 | 4.93 | 2170.82..2175.75 | 230.1 | 876 | 0.00 | 1998/1598 |
| `gemm71_touched` | `strips_first` | `500x2000x250000` | 8 | `touched` | `first` | 3 | 2536.19 | 8.45 | 2532.22..2540.67 | 197.2 | 876 | 0.00 | 1998/1690 |
| `gemm71_touched` | `baseline` | `500x2000x250000` | 1 | `touched` | `baseline` | 3 | 18889.87 | 70.77 | 18874.22..18944.99 | 26.5 | 514 | 0.00 | 2000/1798 |
| `gemm71_touched` | `strips_all` | `500x2000x250000` | 1 | `touched` | `all` | 3 | 18897.60 | 19.56 | 18881.37..18900.93 | 26.5 | 514 | 0.00 | 2000/1780 |
| `gemm71_touched` | `strips_first` | `500x2000x250000` | 1 | `touched` | `first` | 3 | 18884.84 | 45.93 | 18870.48..18916.41 | 26.5 | 514 | 0.00 | 2000/1771 |

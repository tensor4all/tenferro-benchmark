# n30m14 sampled-einsum circuit fixture

The workload of tenferro-benchmark#551: the 30-qubit, 14-cycle Sycamore circuit
from `Fanerst/sampled-einsum`, evaluated as one sampled einsum at 1000
bitstrings.

## Provenance

- Source: <https://github.com/Fanerst/sampled-einsum> at commit
  `c482b79a0f1e407390ef7822a89e7706220021d1`, directory `data/n30m14/`.
- Produced there by `scripts/export_circuit.py`; the same export is the one
  tenferro-rs used for the #2675 / #2742 work.
- License: Apache-2.0 (the repository's license), ported/exported with
  attribution in the upstream crate; kept here unmodified.

## Files

| file | size | contents |
|---|---:|---|
| `network.json` | 125,505 B | 224 input label lists, 30 output labels, the 223-pair contraction path, 1000 bitstrings, `reference` and `artensor` amplitudes, `tree_complexity` |
| `tensors.bin` | 44,864 B | one little-endian complex128 block per input, `2^rank` entries of 16 bytes |
| `export.log` | 454 B | the exporter's summary line |

SHA-256:

```
ca3bfccc01792b0e3395ff96316d011ae36d95347f83770268f64a058d2f79b5  network.json
ee08ac4171a06241c9e795f5dad409bed005b109d88c1c4e35b4f1bb46a7fdbc  tensors.bin
31f9a6e9d7ec8bf8f32603ef53a0a7d6d09d7fefb5ef464a91498d59e8117ab5  export.log
```

## Shape of the workload

- Each input is a rank-`k` tensor of shape `[2; k]`, one axis per label.
- The contraction follows `path` (JAX-style pairs over a shrinking operand
  list), which is what makes the run comparable with the upstream numbers.
- All 30 output labels are sampled, so the result is `[n_bitstrings]` of
  complex amplitudes; `reference.json`'s `reference` array is the dense
  reference for those same amplitudes.
- `artensor` is the sparse-state result the exporter also recorded, and
  `tree_complexity` is the upstream tree's cost summary.

Do not edit these files: the checksums above are what the runner checks and
what makes the case comparable with the upstream measurements.

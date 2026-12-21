# Patch `0148` Wave 14.2 verification receipts (`TF_DSV41_TAIL_RECYCLE`)

Measured on `2x NVIDIA DGX Spark` (`GB10 sm_121`, TP=2 over 200GbE RoCE, `DeepSeek-V4.1-Flash-1214` EXL3 2.8 bpw, `ReleaseSafe`, `TF_DSV41_BRANCHES=0`, `TF_DSV41_PF_OVERLAP=0`, `TF_DSV41_EXPERT_TOPP=0.85`, `TF_DSV41_SPEC_DRAFT=1`, `TF_DSV41_SPEC_NUCLEUS=1`, `TF_DSV41_GRAPHS=1`, `TF_DSV41_DRAFT_GRAPHS=1`).

- **Base (`w142_0147`)**: Unified Wave 14.2 `main` (`1ce28b9630` + `patches/0001`–`0147`, tree `359ce1f32bcbc15b6f71529b8cb1f83e9dac9451`)
- **Head default-off (`w142_0148_off`)**: `patches/0001`–`0148` (tree `8da246841d226411e3a6a626b20264acfaaa8de3`), `TF_DSV41_TAIL_RECYCLE=0`
- **Head opt-in (`w142_0148_on`)**: `patches/0001`–`0148`, `TF_DSV41_TAIL_RECYCLE=2`, `TF_DSV41_DRAFT_DEPTH=15`, `TF_DSV41_HYBRID_SPARK=0`

## Summary

| Metric | `0147` (`main`) | `0148` default-off (`0`) | `0148` opt-in (`2`) |
|---|---:|---:|---:|
| `bench/speed.py --suite exact` vs `0147` | reference (`5/5` intra, `0` err) | **13/13 equal** (`5/5` intra, `0` err) | **13/13 equal** (`5/5` intra, `0` err) |
| `decode.code.tok_s` (256 tok, 3-rep median) | 101.6 (`0.257s` TTFT) | **103.4** (`0.260s` TTFT) | 101.4 (`0.260s` TTFT) |
| `decode.mia.tok_s` (256 tok, 3-rep median) | 51.7 (`0.213s` TTFT) | 50.3 (`0.212s` TTFT) | 51.2 (`0.215s` TTFT) |
| `decode.prose.tok_s` (256 tok, 3-rep median) | 47.4 (`0.249s` TTFT) | **49.7** (`0.250s` TTFT) | **47.6** (`0.253s` TTFT) |
| Verbatim Python class edit (328 tok, `T=0`, 3-rep median) | 145.74 (`a9f51a5bc7db09bc`) | 145.03 (`a9f51a5bc7db09bc`) | **186.56 (+28.0%)** (`a9f51a5bc7db09bc`, `draft: false` identical) |
| Cold prefill (`~6.3K–6.7K` tok, `SHA 565339bc4d33d728`) | 2,309.9 tok/s (`2.732s`) | 1,794.9 tok/s (`3.750s`, cold graph) | **2,405.7 tok/s** (`2.711s`) |

*(Historical `flash17` matched alternating ABBA receipts from the initial review remain in [`results/tail-recycle-0096-20261208/`](../tail-recycle-0096-20261208/README.md).)*

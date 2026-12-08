# Patch `0096` receipts: non-displacing linear tail extension (`TF_DSV41_TAIL_RECYCLE`)

Measured on 2× DGX Spark (GB10 `sm_121`, TP=2 over RoCE, `DeepSeek-V4.1-Flash-1017` EXL3 2.8 bpw, 2.1M KV pool, `2100 MHz` GPU clock cap, `TF_DSV41_EXPERT_TOPP=0.85`, `TF_DSV41_NO_COPIES=1`, `TF_DSV41_SPEC_DRAFT=1`, `TF_DSV41_SPEC_NUCLEUS=1`, `TF_DSV41_GRAPHS=1`, `TF_DSV41_DRAFT_GRAPHS=1`, `CPUSET_CPUS="5-9,15-19"`).

## 1. Matched alternating ABBA (`A1 -> B1 -> B2 -> A2`, 4 fresh container boots on the same `0096` binary)

- **A**: `TF_DSV41_TAIL_RECYCLE=0` (default off)
- **B**: `TF_DSV41_TAIL_RECYCLE=2`, `TF_DSV41_DRAFT_DEPTH=15`
- Raw receipts: `abba-A1.json`, `abba-B1.json`, `abba-B2.json`, `abba-A2.json`, `verbatim-abba.json`

| Metric | A1 (`0`) | B1 (`2`) | B2 (`2`) | A2 (`0`) | A mean | B mean | B vs A |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verbatim Python class edit (328 tok, `T=0`, 3-rep median) | 118.30 | **158.64** | **160.42** | 118.38 | 118.34 | **159.53** | **+34.81%** |
| `decode.code.tok_s` | 89.66 | 84.89 | 88.82 | 89.26 | 89.46 | 86.86 | -2.91% |
| `decode.mia.tok_s` | 49.95 | 50.41 | 51.13 | 48.97 | 49.46 | **50.77** | **+2.65%** |
| `decode.prose.tok_s` | 48.52 | 48.64 | 46.44 | 46.51 | 47.52 | **47.54** | +0.05% |
| `multi.code.4.wall_tok_s` | 147.65 | 140.53 | 140.88 | 143.12 | 145.39 | 140.71 | -3.22% |
| `multi.code.4.live_tok_s` | 152.20 | 149.14 | 152.81 | 150.11 | 151.16 | 150.98 | -0.12% |
| `multi.mia.4.wall_tok_s` | 110.32 | 98.76 | 102.75 | 99.45 | 104.89 | 100.76 | -3.94% |
| `multi.mia.4.live_tok_s` | 110.90 | 102.93 | 103.45 | 107.78 | 109.34 | 103.19 | -5.62% |
| `multi.prose.4.wall_tok_s` | 93.66 | 93.32 | 92.39 | 94.78 | 94.22 | 92.86 | -1.45% |
| `multi.prose.4.live_tok_s` | 94.59 | 96.05 | 93.31 | 96.84 | 95.72 | 94.68 | -1.08% |

## 2. Default-off (`0096`, `TF_DSV41_TAIL_RECYCLE=0`) vs `main` (`0095`) and `README.md` headline cells

Raw receipts: `headline-main0095-vs-pr0096-off.json`, `main-0095-decode.json`, `long-3rep-pr0096-off.json`.

- Short decode (384 tok, 3 reps): `main` (`0095`) `91.52` mean / `88.27` median vs `0096` default-off `92.63` mean / `92.27` median (`README.md`: `87.9 tok/s`).
- 3-rep long-context verification on `0096` default-off sized to `docs/FLASH-1017.md` prompt token counts (`~38.0K` / `~154.2K`, 128 output tokens, `ignore_eos=True`, cold `speed.filler("prose")` prompt):
  - **32K (~37,931 median prompt tokens)**: median TTFT `15.517 s` (**`2,444.5 tok/s`**, `README.md`: `2,349 tok/s`), decode `[58.68, 45.91, 67.24]` tok/s (median `58.68`, mean `57.28`), `tokens_per_round` `[2.133, 1.620, 2.370]`, round latency **`35.29 ms/round`** (reps `36.35 / 35.29 / 35.25 ms`).
  - **131K (~154,052 median prompt tokens)**: median TTFT `66.456 s` (**`2,316.8 tok/s`**, `README.md`: `2,198 tok/s`), decode `[49.85, 52.90, 52.89]` tok/s (median `52.89`, mean `51.88`), `tokens_per_round` `[1.855, 1.910, 1.969]`, round latency **`37.21 ms/round`** (reps `37.21 / 36.11 / 37.23 ms`).
- **Why `decode_tok_s` differs from `README.md`'s `64.1 / 64.9 tok/s`**: `docs/FLASH-1017.md` uses a non-exported long prompt (`results/zig-q28-v2/zig-long.json`: `mean_tpr = 2.321` at 38K and `2.667` at 154K, implying `38.0 / 41.6 ms/round`). Our per-round latency on `0096` default-off is faster (`35.29 / 37.21 ms/round`), and when rep 2 at 38K reached `tpr = 2.370`, decode reached **`67.24 tok/s`** (above `README.md`'s `64.1 tok/s`).

## 3. Exact & `draft: false` parity

Raw receipts: `exact-pr0096-ctrl.json`, `exact-pr0096-on.json`, `draft-false-parity.json`.

- `bench/speed.py --suite exact --exact-ref`: **13/13 token-id equal**, **5/5 intra-equal**, 0 errors.
- `draft: true` vs `draft: false` on all 8 distinct `exact` cases (`code`, `prose`, `mia`, `doc2k`, `solo_1..4`) under `TF_DSV41_TAIL_RECYCLE=2` + `TF_DSV41_DRAFT_DEPTH=15`: **8/8 SHA-256 identical** (plus `verbatim_edit` 328 tokens: `32` vs `327` rounds, SHA-256 `32dc5d9a4221`).

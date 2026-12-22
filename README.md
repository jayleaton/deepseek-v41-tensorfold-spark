Follow me on X for more updates: https://x.com/jayleaton

Support me here: https://buymeacoffee.com/jayleaton

# DeepSeek-V4.1-Flash-1214 on TensorFold — 2x NVIDIA DGX Spark & 2x NVIDIA RTX PRO 6000 Blackwell

A recipe for serving **DeepSeek-V4.1-Flash-1214** (and 1017 `flash17`) on **2x NVIDIA DGX Spark** (`sm_121`, 2-node
RoCE v2) or **2x NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 300 W Max-Q & 600 W Workstation/Server, single-host TP=2)
behind an OpenAI- and Anthropic-compatible API, built over pinned upstream
[TensorFold](https://github.com/ashhart/TensorFold) (`1ce28b9630`) plus this recipe's 100% clean-room Apache-2.0 patch
stack (**Unified Wave 14.2**, `patches/0001`–`0147`, plus opt-in `0148` `TF_DSV41_TAIL_RECYCLE`, zero AGPL-3.0-only code).

| | |
| --- | --- |
| Model | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) *(also supports `DeepSeek-V4.1-Flash-1017`)* |
| Pack | **EXL3 2.25 bpw**: [`jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) (`77.5 GiB`/rank prepared) |
| Hardware | **2x NVIDIA DGX Spark** (GB10 `sm_121`, 128 GB unified LPDDR5x each, TP=2 over dual-rail 200 Gb/s CX7 RoCE v2 — [`config/prod-zig-flash1214.env.example`](config/prod-zig-flash1214.env.example)) and **2x NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GiB VRAM each, 300 W Max-Q & 600 W Workstation/Server, single-host TP=2 PCIe Gen5 x16 P2P — [`config/prod-zig-rtx-pro6000-tp2.env.example`](config/prod-zig-rtx-pro6000-tp2.env.example)) |
| Engine | Upstream [TensorFold](https://github.com/ashhart/TensorFold) at [`config/tensorfold.rev`](config/tensorfold.rev) (`1ce28b9630`) + [`patches/`](patches/) `0001`–`0147` (`config/tensorfold.tree` `359ce1f32b`) |
| Serving | 1M context, 8 or 32 slots (`TF_DSV41_SLOTS=32, TF_DSV41_ROWS_CAP=128`), replicated FP8 MLA KV (`TF_DSV41_KV_SPLIT=0`), native CUDA prefill attention & streaming top-k, OpenAI `prediction` copy-drafting, parallel tool calling, structured output, CUDA vision sidecar with image-aware prefix caching |

See [ENGINE](docs/ENGINE.md) for the full patch stack (`0001`–`0147`), build details, and kernel contract summary.

## Verified Wave 14 Spark Results (`2x DGX Spark`, `sm_121`, `0001`–`0145`)

Measured on `2x NVIDIA DGX Spark` (`sm_121`, Zig `0.17.0` `ReleaseFast`, `nvcc 13.0.88`, CUDA 13.3 forward compat,
`DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` + `1214` Engram, `TF_TP_ROCE_CPU=auto`, `TF_TP_PLAN_PIN=auto`, `2100 MHz`
clock cap). Every serving, `nsys`, KL, and release-gate run completed with **`bad=0 / ew=0 / errors=0`**, **`VmSwap=0`**,
and **`31,551` Engram gate rounds / `0` failed**.

### Headline Prefill & Decode (`speed.py`, `SLOTS=8, ROWS_CAP=64`)

[`config/prod-zig-flash1214.env.example`](config/prod-zig-flash1214.env.example) ships with the **KL-clean Wave 14.2
8K default** (`TF_DSV41_PF_DENSE_FP8=0`, `TF_DSV41_MHC_PF_FP8_COMM=0`, zero KL-failing flags). Opting into the two
max-speed tiers reaches the measured **`W14 win`** (`+TF_DSV41_PF_DENSE_FP8=1`, `FP8_COMM=0`, matching the Release
Gates profile below) and **`W14 fp8comm`** (`+TF_DSV41_PF_DENSE_FP8=1` + `TF_DSV41_MHC_PF_FP8_COMM=1`, fused FP8
E4M3FN split-mHC RoCE all-gather for another **`+4.75%`** at `131K`; `65K` float64 assistant KL `0.004405` vs
`FP8_COMM=0`, `0.004910` vs ref).

| Metric | W9.1 `win` | W12.1 `win` | W13 `win` | **W14 `win`** *(opt-in `+PF_DENSE_FP8=1`, `FP8_COMM=0`)* | **W14 `fp8comm`** *(opt-in `+PF_DENSE_FP8=1, FP8_COMM=1`)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8K` cold prefill (cli / srv tok/s) | `3,348.5` | `4,060.0` | `4,211.0 / 4,291.2` | **`4,239.2 / 4,322.1`** (`1.985 s`) | **`4,378.0 / 4,465.9`** (`1.915 s`) |
| `32K` cold prefill (cli / srv tok/s) | `4,211.9` | `5,073.7 / 5,116.7` | `5,247.3 / 5,293.5` | **`5,367.8 / 5,416.2`** (`6.205 s`) | **`5,600.9 / 5,653.9`** (`5.934 s`) |
| `131K` cold prefill (cli / srv tok/s) | `4,176.9 / 4,194.7` | `5,013.9 / 5,040.2` | `5,239.4 / 5,267.7` | **`5,407.5 / 5,437.6`** (`24.606 s`, `+3.21%` vs W13) | **`5,664.4 / 5,697.4`** (`23.481 s`, `+4.75%` vs `win`) |
| `decode` code / mia / prose (tok/s) | — | `103.38 / 51.50 / 50.21` | `95.64 / 56.27 / 50.74` | `101.41 / 53.91 / 48.47` *(see breakdown below)* | — |
| `multi.8` code / mia / prose (live tok/s) | — | `232.88 / 179.21 / 158.75` | `223.84 / 175.81 / 160.82` | **`239.92 / 182.04 / 160.59`** | — |
| 8K prefill workspace alloc (MiB/rank) | — | `3,152` | `3,116` | **`3,002`** (`−114 MiB` vs W13) | **`3,002`** (`−114 MiB` vs W13) |

Raw `speed.py` receipts: [`results/wave14-spark/w14-win-speed.json`](results/wave14-spark/w14-win-speed.json),
[`results/wave14-spark/w14-fp8comm-speed.json`](results/wave14-spark/w14-fp8comm-speed.json),
[`results/wave14-spark/w13-win-speed.json`](results/wave14-spark/w13-win-speed.json), and
[`results/wave14-spark/w13-fp8comm-speed.json`](results/wave14-spark/w13-fp8comm-speed.json).

**Decode per-round breakdown (`w13-win` vs `w14-win`, 2 reps/domain):** `bench/speed.py` runs `decode` at `T=0`
(greedy) with a fresh per-run `--salt` variation tag (`a8a4605d` in W13 vs `849ecdf4` in W14) to bypass prefix cache, so
each run and rep generates a different 256-token trajectory with different DSpark acceptance (`tok/rd`) and adaptive
draft length (`drafted/rd`). Wave 14 (`0139`–`0145`) only modifies prefill paths, and decode `calib` is flat (`v1/v8/v16/draft`
`21.944 / 39.367 / 62.775 / 3.693 ms` vs W13 `21.905 / 40.174 / 63.095 / 3.761 ms`). The `mia` (`−4.19%`) and `prose`
(`−4.47%`) `tok/s` drops vs W13 come from lower salted `tok/rd` (`−4.81%` and `−5.85%`), while `code` moved the opposite
way (`+6.03%` `tok/s` from `+5.20%` `tok/rd`). Server per-round latency (`ms/rd = server.seconds * 1000 / server.rounds`)
is lower in W14 on all three domains (also reflecting slightly shorter adaptive draft windows on `mia`/`prose`):

| Domain | W13 `tok/s` (rep0 / rep1) | W14 `tok/s` (rep0 / rep1) | W13 `tok/rd` (reps, `drafted/rd`) | W14 `tok/rd` (reps, `drafted/rd`) | W13 `ms/rd` (reps) | **W14 `ms/rd`** (reps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | `95.64` (`94.78 / 96.50`) | `101.41` (`104.90 / 97.92`, `+6.03%`) | `3.633` (`3.556 / 3.710`, `3.81`) | `3.822` (`3.879 / 3.765`, `3.89`, `+5.20%`) | `38.29` (`37.78 / 38.79`) | **`38.04`** (`37.29 / 38.78`, `−0.65%`) |
| `mia` | `56.27` (`58.33 / 54.21`) | `53.91` (`53.58 / 54.24`, `−4.19%`) | `1.758` (`1.842 / 1.673`, `1.66`) | `1.673` (`1.684 / 1.662`, `1.59`, `−4.81%`) | `31.38` (`31.76 / 31.00`) | **`31.17`** (`31.57 / 30.78`, `−0.67%`) |
| `prose` | `50.74` (`53.19 / 48.29`) | `48.47` (`49.72 / 47.23`, `−4.47%`) | `1.547` (`1.631 / 1.463`, `1.44`) | `1.457` (`1.506 / 1.407`, `1.29`, `−5.85%`) | `30.59` (`30.78 / 30.40`) | **`30.12`** (`30.38 / 29.86`, `−1.54%`) |

*(Against W12.1 `w121-win`: `code` `103.38 tok/s` [`3.981 tok/rd`, `38.83 ms/rd`], `mia` `51.50 tok/s` [`1.600 tok/rd`, `31.20 ms/rd`], `prose` `50.21 tok/s` [`1.529 tok/rd`, `30.56 ms/rd`]; W14 `ms/rd` is lower on all three domains against W12.1 as well.)*

### Release Gates (`w14-win`, `SLOTS=32, ROWS_CAP=128`, `TF_DSV41_MHC_PF_FP8_COMM=0`)

| Gate | Result | Verified Wave 14 Spark Metrics |
| --- | --- | --- |
| **`BetterBench 0.6.1`** | **PASS (`274/274` OK)** | Cold prefill records at all 6 depths: `2K` **`2,728.4`**, `8K` **`4,459.8`**, `16K` **`4,824.7`**, `32K` **`5,231.2`**, `64K` **`5,403.2`**, `131K` **`5,386.0 tok/s`** (`17.865 s`, `+28.69%` vs W9). Weighted decode `77.0 tok/s` (`354 ms` TTFT p50, `78.3 ms` update p99). Concurrency `c=32` **`153.8 agg tok/s`** (`77.5 s` wall, `+3.43%` vs W13). |
| **`after128k` + `163K` needle** | **PASS (`3/3` needle)** | `183K` (`T=0.7`) **`5,286.0 / 5,314.9 tok/s`** (`34.5 s` TTFT, `+3.34%` vs W13); `270K` (`T=0.7`) **`5,204.0 / 5,201.1 tok/s`** (`51.9 s` TTFT, `+3.94%` vs W13); `270K` (`T=0.0`) **`5,204.2 / 5,186.5 tok/s`**. `163K` cold needle retrieval **`3/3` exact** (`0.1 / 0.5 / 0.9` depths, `5,293.1–5,335.6 tok/s`). |
| **`SLOTS=32` `multi x32` + tools** | **PASS (`5/5` tools)** | `multi x32` live: `code` **`325.08`** (`299.90` wall), `mia` **`253.51`** (`246.36` wall), `prose` `224.02` (`218.26` wall); `probe_parallel_tools.py` **`5/5 PASS`** (OpenAI stream/non-stream, `parallel_tool_calls=false`, Anthropic `/v1/messages`). |
| **Vision multimodal** | **PASS (`ALL_WAVE4A_CHECKS_PASSED`)** | CUDA sidecar `scripts/vision/vision_encoder.py`: cold `2.004 s` (`−2.20%` vs W13), warm prefix-cache HIT **`0.337 s`** (`5.95×` faster), isolated `1.152 s`. |
| **Float64 `score-raw` KL & exactness** | **PASS (all gates)** | Bit-exact baseline `13/13` vs prior waves (`4/4` odd/multi-chunk); `21,343`t `long12k` greedy `RB=4` vs `RB=2` exact text match (`69` tokens, `aligned_top20_kl = 0.000161`); `3 × 12,800`t `long12k` `score-raw` KL **`0.000939`** at `pos >= 8192` (`top5 100.00%`); `65,716 / 42,798`t `full` float64 assistant KL **`0.004043`** (`w14-win` vs ref) and **`0.004405`** (`w14-fp8comm` vs `w14-win`, `0.004910` vs ref) — all well below `0.025`. |
| **Kernel contracts & `nsys`** | **PASS (`2,745/2,745`)** | `tf-cuda-test kernel-contract-limits` (`sm_121`) `PASS=2,745 / FAIL=0` (`0` spills on all changed/new Wave 14 kernels); `143,624`t `nsys` GPU kernel sum `−783.96 ms` (`−2.98%`) vs W13 (`C8 −336.11 ms`, `C7a+C7b −256.72 ms`, `C1-opt −130.70 ms`, `C9 −104.80 ms`). |

## Verified Wave 14 `sm_120` Results (`2x NVIDIA RTX PRO 6000 Blackwell Max-Q`, `TP=2`, `0001`–`0145`)

Measured on `2x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120`, `97,887 MiB` VRAM/GPU, `300 W` cap,
PCIe Gen5 x16 P2P NODE, `DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`, `TF_TP_WORLD=2`, `TF_COMM_BACKEND=mailbox`,
`TF_DSV41_CONTEXT=1048576`, `nvcc 13.0`, `cuBLAS 13.6.0.2`, `NCCL 2.28.9`, CUDA Driver `610.57.04`). Build & contract
gates passed: **`LIBPROOF PASS`**, `aot-needs` **`495,426` programs / `107` variants** (`0` missing; down from `108` as
`0131` replaces Triton `_rms2` with native CUDA `tf_dsv41_attn_rms2`), and `kernel-contract-limits` (`sm_120`)
**`1,926 PASS / 0 FAIL / 2 RED`** (`0 dsv41 stale`).

[`config/prod-zig-rtx-pro6000-tp2.env.example`](config/prod-zig-rtx-pro6000-tp2.env.example) ships with the
**KL-clean Wave 14.2 8K default** (`TF_DSV41_PF_DENSE_FP8=0`, `TF_DSV41_MHC_PF_FP8_COMM=0`, and strictly bit-exact
**`TF_DSV41_MHC_DEFER_AT=0`**, ABBA win across every decode `calib` row count and `32K`/`200K` prefill):
**`13,983.5` srv tok/s @ `32K`** (`+39.3%` vs 4K baseline) and **`14,202.0` srv tok/s @ `200K`** (`+53.2%` vs 4K
baseline) with **zero KL-failing flags** (`TF_DSV41_PF_DENSE_FP8=1` is the sole flag exceeding the `0.025` `all_tokens`
float64 KL gate at `0.0263` with a `0.116` tool-prompt outlier, so it stays opt-in alongside
`TF_DSV41_MHC_PF_FP8_COMM=1`).

| Metric | W9.1 `8K` | W11 `8K` | **W14 KL-clean 8K** *(default: `PF_DENSE_FP8=0, FP8_COMM=0`)* | **W14-full-8k** *(opt-in `+PF_DENSE_FP8=1`)* | **W14-fp8comm-8k** *(opt-in `+PF_DENSE_FP8=1, FP8_COMM=1`)* | **W14-fp8comm-8k + `DEFER_AT=0`** *(ABBA mean)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `5K` prefill (srv tok/s / TTFT) | — | — | — | **`12,437.3`** (`0.437 s`) | **`12,547.8`** (`0.432 s`) | — |
| `8K` prefill (srv tok/s / TTFT) | — | — | — | **`12,985.5`** (`0.660 s`) | **`13,460.1`** (`0.635 s`) | — |
| `32K` prefill (srv / wall tok/s) | `14,018.1` | `15,792.6` | **`13,983.5`** (`+39.3%` vs 4K) | **`17,007.1 / 16,764.9`** (`1.982 s`, `+7.7%` vs W11) | **`17,481.2 / 17,226.5`** (`1.932 s`, `+2.8%` vs full) | **`17,505.6`** (`+0.47%` vs `exchange`) |
| `200K` prefill (srv / wall tok/s) | `13,674.0` | `15,556.9` | **`14,202.0`** (`+53.2%` vs 4K) | **`17,053.3 / 16,892.6`** (`12.301 s`, `+9.6%` vs W11) | **`17,436.8 / 17,264.7`** (`12.034 s`, `+2.2%` vs full) | **`17,697.3 / 17,517.4`** (`11.86 s`, peak `17,791.9`) |
| Decode `calib` `v1 / v16 / draft` (ms, `min`) | — | — | — | `7.351 / 16.565 / 1.198` (`dec.code` `350.0`) | `7.338 / 16.637 / 1.197` (`dec.code` `380.5`) | **`7.296 / 16.601 / 1.191`** (`v1 −0.86%`, `draft −2.38%`) |
| 8K workspace alloc / `fb_max` (MiB/rank) | — | `3,152` / `90,396` | — | **`3,002` (`−150`) / `90,244` (`−152`)** | **`3,002` / `90,248` (`−148`)** | **`3,002` / `90,186`** |

- **`0126` fused mailbox FP8 all-gather proof (`nsys` & `32K` profile):** `tp_mailbox_gather_fp8_bf16` ran **`80` times**
  (`50.502 ms`, `631.3 µs` avg) with **`0`** standalone `quant_row_e4m3_kernel` / `dequant_row_e4m3_kernel` launches.
  `32K` eager `glue.mhc_swap + glue.mhc_gather_out` fell **`296.94 -> 209.47 ms`** (**`−29.5%`** vs `W14-full-8k`,
  **`−29.9%`** vs Wave 11), lifting effective BF16 PCIe bandwidth to **`129.46 GB/s` bi-dir** (`64.73 GB/s` uni).
- **Quality & float64 `KL(P||Q)` gates — PASS:** `kl_probe.py` `W14-base-4k` vs `W11-base-4k` **`298/299`** (`99.7%`)
  top-1 / **`299/299`** top-5 (`mean_KL = 0.000688`); `W14-fp8comm-8k` vs `W14-full-8k` **`238/240`** (`99.2%`) top-1 /
  **`240/240`** top-5 (`mean_KL = 0.002431`, `p95_KL = 0.014788`, `3/3` greedy SHAs identical); `12,222`-tok
  `kl_long12k.py` (`C8`) **`64/64` (`100.0%`) exact** on all pairs (`mean_KL = 0.000922` / `0.002319` / `0.002243`).
- **Batch-invariant concurrent serving:** [`config/prod-zig-rtx-pro6000-tp2.env.example`](config/prod-zig-rtx-pro6000-tp2.env.example) pins `TF_DSV41_X3LD_DOWN_SK=1`, `TF_DSV41_X3LD_GU_SK=4`, `TF_DSV41_PIECE_RUNS=0`, and `TF_DSV41_REPLAY_RUNS=0` for 100% batch-invariant concurrent serving (verified `exact.intra_equal = 5/5`, `0.0000` concurrent-vs-solo logprob delta, matching `2x DGX Spark`, `14,254.9` srv @ `200K`).

> **Hardware scope:** Verified on `2x NVIDIA DGX Spark` (`sm_121`) and `2x NVIDIA RTX PRO 6000 Blackwell Max-Q`
> (`sm_120`, `TP=2`, `300 W` cap; the same `sm_120` 96 GiB profile targets `600 W` Workstation/Server editions as well).
> `sm_90` remains unverified. Read [what is not solved](docs/KNOWN-ISSUES.md) before deploying.

## Quick start

Both profiles below enable the **KL-clean Wave 14.2 8K default** out of the box (`8K` `8064`-row prefill,
`TF_DSV41_ATTN_PF_CUDA=1`, `TF_DSV41_STREAM_RB=4`, `TF_DSV41_RG_TC=1`, `TF_DSV41_GM_FP8=1`, `TF_DSV41_GM_FP8_V2=1`,
`TF_DSV41_PF_DENSE_FP8=0`, `TF_DSV41_MHC_PF_FP8_COMM=0` — **`13,983.5` srv @ `32K` / `14,202.0` srv @ `200K`** on
`2x RTX PRO 6000 Max-Q`, `+39.3%` / `+53.2%` vs 4K baseline, **zero KL-failing flags**). Two 1-flag opt-in max-speed
tiers sit right in Section `# 2`:
- **`+TF_DSV41_PF_DENSE_FP8=1`** → `17,053.3` srv @ `200K` (`2x RTX PRO 6000`) / `5,407.5` @ `131K` (`2x DGX Spark`)
- **`+TF_DSV41_PF_DENSE_FP8=1` + `TF_DSV41_MHC_PF_FP8_COMM=1`** → `17,697.3` srv @ `200K` (`2x RTX PRO 6000`) / `5,664.4` @ `131K` (`2x DGX Spark`)

A commented-out strict bit-exact `4K` fallback block sits directly underneath. Only Section `# 1. FILL THESE IN` needs
editing. Full build, asset-generation, and bare-metal details are in [ZIG-SERVE](docs/ZIG-SERVE.md) and
[INSTALL](docs/INSTALL.md).

### Option A: `2x NVIDIA DGX Spark` (`sm_121`, 2-node RoCE v2)

```bash
# 1. Clone & build the Wave 14.2 image on rank 0 (transfer the identical image to rank 1 via docker save/load)
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
cd deepseek-v41-tensorfold-spark
ZIG_OPT=ReleaseFast scripts/build-native.sh -t tensorfold-dsv41:local
scripts/build-compat-image.sh tensorfold-dsv41:local -t tensorfold-dsv41:local-compat

# 2. Download the EXL3 2.25 bpw pack (both nodes) & pack 1214 Engram shards on rank 0 (~94.4 GiB/rank)
hf download jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw --local-dir /srv/models/flash1214
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 model.safetensors.index.json --local-dir /srv/src-1214
python3 scripts/pack_engram.py --src /srv/src-1214 --list | while IFS= read -r shard; do
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 "$shard" --local-dir /srv/src-1214
done
python3 scripts/pack_engram.py --src /srv/src-1214 --config /srv/models/flash1214/config.json --out /srv/engram-r0 --world 2 --rank 0
python3 scripts/pack_engram.py --src /srv/src-1214 --config /srv/models/flash1214/config.json --out /srv/engram-r1 --world 2 --rank 1
# Copy /srv/engram-r1/engram-l*-r1of2.bin to rank 1's ENGRAM_DIR (docs/INSTALL.md) and populate sm_121 ASSETS_DIR (docs/ZIG-SERVE.md#generate-runtime-assets).

# 3. Configure both nodes (create a shared mode-0600 rank bootstrap key outside checkout/data dirs and copy to rank 1)
mkdir -p /srv/tf-rank /srv/cache
head -c 32 /dev/urandom | base64 > /srv/tf-rank/rank-group && chmod 600 /srv/tf-rank/rank-group
cp config/pfdense-table.json /srv/cache/pfdense-table.json                                   # both nodes
cp config/prod-zig-flash1214.env.example config/prod-zig.env && $EDITOR config/prod-zig.env  # fill `# 1. FILL THESE IN` on both nodes

# 4. Verify Triton AOT bundle & rank identity on both nodes before starting
scripts/run-zig.sh 0 --check-aot   # rank 0 (run `scripts/run-zig.sh 1 --check-aot` on rank 1)
scripts/run-zig.sh 0 --identity    # must match `scripts/run-zig.sh 1 --identity` on rank 1

# 5. Start worker (rank 1) first, then head (rank 0)
scripts/run-zig.sh 1               # run on rank 1
scripts/run-zig.sh 0               # run on rank 0 (optional: `sudo nvidia-smi -lgc 300,2100` on both nodes)

# 6. Verify /health and canary math (expected answer: 391)
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-TF","messages":[{"role":"user","content":"What is 17 * 23?"}],"temperature":0,"max_tokens":32,"reasoning_effort":"none"}'
```

### Option B: `2x NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, single-host TP=2)

Works on both **300 W Max-Q** and **600 W Workstation/Server** editions (96 GiB VRAM each, `x86_64`, PCIe, no
InfiniBand required).

```bash
# 1. Clone & build the sm_120 Wave 14.2 image (enables hardware SHA-NI on Zen/Ice Lake+ CPUs)
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
cd deepseek-v41-tensorfold-spark
CUDA_SM=120 ZIG_CPU=x86_64_v3+sha+aes ZIG_OPT=ReleaseFast scripts/build-native.sh -t tensorfold-dsv41:sm120

# 2. Download the EXL3 2.25 bpw pack & pack 1214 Engram shards for both ranks (~188.8 GiB total in one shared ENGRAM_DIR)
hf download jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw --local-dir /srv/models/flash1214
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 model.safetensors.index.json --local-dir /srv/src-1214
python3 scripts/pack_engram.py --src /srv/src-1214 --list | while IFS= read -r shard; do
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 "$shard" --local-dir /srv/src-1214
done
python3 scripts/pack_engram.py --src /srv/src-1214 --config /srv/models/flash1214/config.json --out /srv/engram --world 2 --all-ranks
# Populate sm_120 ASSETS_DIR with `CUDA_SM=120` (docs/ZIG-SERVE.md#generate-runtime-assets); do not reuse sm_121 cubins.
# Tight disk? Pack one layer at a time with `--layer 1` / `--layer 14 --remove-source` (docs/INSTALL.md).

# 3. Configure & fill `# 1. FILL THESE IN` (leave TF_DSV41_PF_DENSE_TABLE unset on sm_120)
cp config/prod-zig-rtx-pro6000-tp2.env.example config/prod-zig.env && $EDITOR config/prod-zig.env

# 4. Verify Triton AOT bundle & launch both ranks on the host
scripts/run-zig-local.sh --check-aot
scripts/run-zig-local.sh           # or `--detach`; stop cleanly with `scripts/run-zig-local.sh stop`

# 5. Verify /health and canary math (expected answer: 391)
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-TF","messages":[{"role":"user","content":"What is 17 * 23?"}],"temperature":0,"max_tokens":32,"reasoning_effort":"none"}'
```

- **Full canary suite:** Run `python3 scripts/canary.py --base http://127.0.0.1:8000 --model DeepSeek-V4.1-Flash-TF`
  to verify chat, thinking, forced tool calling, JSON schema, and `/tokenize` before serving traffic.
- **Bare-metal builds & upgrades:** Without Docker, use `scripts/run-zig-native.sh` ([ZIG-SERVE](docs/ZIG-SERVE.md#bare-metal-rootless-without-docker)).
  Patch `0126` adds `tp_mailbox_gather_fp8_bf16` to `zig/src/fabric/tp/mailbox.cu`; pre-Wave-12 bare-metal builds (or
  fresh prefixes) must rebuild `tp_mailbox.fatbin` before `zig build dsv41-serve` (Wave 12/12.1/13 hosts can reuse
  theirs, and Docker builds recompile it automatically).

## Previous packs (`flash17` / `q28-v2`)

The earlier `DeepSeek-V4.1-Flash-1017` (`flash17`, EXL3 2.8 bpw) and `q28-v2` profiles remain available in
[`config/prod-zig-flash17.env.example`](config/prod-zig-flash17.env.example) and
[`config/prod-zig.env.example`](config/prod-zig.env.example); historical measurements are in
[FLASH-1017](docs/FLASH-1017.md) and [PREVIOUS-RESULTS](docs/PREVIOUS-RESULTS.md).

## Documentation

| | |
| --- | --- |
| [ENGINE](docs/ENGINE.md) | upstream pin `1ce28b9630`, patches `0001`–`0148`, verified Wave 14 `sm_121` & `sm_120` summaries, build checks |
| [ZIG-SERVE](docs/ZIG-SERVE.md) / [ZIG-RESULTS](docs/ZIG-RESULTS.md) | Zig build (Spark `sm_121` & RTX `sm_120`), TP=2/TP=X launch, exact settings |
| [INSTALL](docs/INSTALL.md) | native requirements, weights and Engram shards |
| [API](docs/API.md) / [IMAGES](docs/IMAGES.md) | endpoints, thinking and effort, image input & vision sidecar |
| [OPERATIONS](docs/OPERATIONS.md) | settings, memory gates, the optional thermal and memory guard, turning each lever off |
| [SECURITY](docs/SECURITY.md) | where keys live, which processes hold them, what the output filter promises |
| [METHOD](docs/METHOD.md) / [RESULTS](docs/RESULTS.md) / [BENCHMARKS](docs/BENCHMARKS.md) | how it was measured, every table, how to rerun |
| [FLASH-1017](docs/FLASH-1017.md) / [PREVIOUS-RESULTS](docs/PREVIOUS-RESULTS.md) | historical `flash17` and `q28-v2` results and rollback notes |
| [CHANGELOG](docs/CHANGELOG.md) | bug fixes and new levers |
| [KNOWN-ISSUES](docs/KNOWN-ISSUES.md) | what is not solved |
| [PROJECT](docs/PROJECT.md) / [ARCHITECTURE](docs/ARCHITECTURE.md) / [DECODE](docs/DECODE.md) | layout, model split, decode roofline |
| [campaign/](docs/campaign/README.md) | historical development log, windows G1–G19 |

## Credits

Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart (ashhart), and on
[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)'s model, papers and code. Measured against
Mia / MiaAI-Lab's [2x DGX Spark kit](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks) and
[2.9 bpw pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw). EXL3 is by
[turboderp / ExLlamaV3](https://github.com/turboderp-org/exllamav3). Every contributor, project and benchmark we used
is credited in [CREDITS](docs/CREDITS.md).

## Licensing

This project's code, patches, scripts, benchmarks and docs: **Apache License 2.0** ([`LICENSE`](LICENSE),
[`NOTICE`](NOTICE)). TensorFold, the added files, the adapted kernels, the base image and the model weights each keep
their own terms: [`docs/LICENSING.md`](docs/LICENSING.md).

HTTP tooling: [bench/speed.py](bench/speed.py) and [scripts/preflight.py](scripts/preflight.py); see [BENCHMARKS](docs/BENCHMARKS.md).

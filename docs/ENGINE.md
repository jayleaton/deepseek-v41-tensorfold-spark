# Native TensorFold engine

The recipe builds unmodified upstream [TensorFold](https://github.com/ashhart/TensorFold) at the exact commit in
[`config/tensorfold.rev`](../config/tensorfold.rev) (`1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`, tree
`8da246841d226411e3a6a626b20264acfaaa8de3` after patches `0001`–`0148`, including Wave 4B `0033`–`0035`, patch `0036`
forwarding `-Dsm` into `dsv41_images.zig`, Wave 5A `0037`–`0038`, Wave 5D `0039`–`0045`, Wave 6A–6E `0046`–`0067`,
clean-room Apache-2.0 Wave 7A–7C `0068`–`0075` (routed-MoE `x3gm_fp8` BF16 down/combine, fused `1x128` gateup E4M3
quant, pipelined decode + opt-in `BM=128` `TF_DSV41_GM_FP8_V2`, opt-in bit-exact fused/row-sharded prefill mHC
`TF_DSV41_MHC_PF_FUSED`/`TF_DSV41_MHC_PF_SPLIT`, `pfdense_fp8` `BM=256` + L2 weight caching + `pfd_rot_quant2_e4m3`,
pre-sized `longpf.evenRows`, and opt-in `TF_DSV41_PF_KEEP_WS`), clean-room Apache-2.0 Wave 8A–8D `0076`–`0083`
(parallel `router_gemv` select/group + SM-aware wide grid, opt-in `WK=4` split-K `TF_DSV41_ROUTER_SK`, plain `x3ld`
expert-grouped grid, opt-in `TF_DSV41_X3LD_GU_SK`, SM-aware `dspark_emit.mainProj`, opt-in `dense3` non-power-of-two
split-K / `min_tiles` `TF_DSV41_DENSE_NON_POW2_SK`/`TF_DSV41_DENSE_MIN_TILES`, opt-in native CUDA BF16 CSA2/SWA
prefill attention `TF_DSV41_ATTN_PF_CUDA`, and `0083` Wave 8D `x3gm_fp8_*` spill fix replacing nested
non-`__forceinline__` lambdas and tightening live registers with zero new env flags), clean-room Apache-2.0
Wave 9A–9C & 9.1 `0084`–`0091` (`x3gm_fp8` `kloop` `undef` `ae0` PHI elimination + `ClaimAhead`/`Loader` scalarization,
Engram current-layer-first + deferred prefill read-ahead via `shardIndexAll` and `io_uring` full CQ drain + bounded
2-slot staging-buffer recycling under `TF_DSV41_PREFETCH_AHEAD=1`, decode `x3ld` `nexp` clamp to `min(P, Et)`, `x3ld`
`uids`/`members` `__ldcg` guard behind `u < cnt`, opt-in `M <= 8` `dense3` `WK=4` 4-CTA/SM kernels
`TF_DSV41_DENSE3_MINB4`, bounded 8-thread Linux Engram LUT decode across dedup and non-dedup paths, and skipping
redundant `issueEngramFirst` when `Ahead` already prefetched the next in-slice segment — dropping Wave 9's regressed
`router_gemv` fallback trims), clean-room Apache-2.0 Wave 10A–10D `0092`–`0106` (`x3gm_fp8_dn_v2` balanced `WM=2` +
decoupled pipeline + L2-cached `w2`, `pfdense_fp8`/`rot_quant` K-loop `cvta` removal + 32-bit `FastLanes` unpack +
packed `e4m3x2.f32`, opt-in FP16-accum FP8 MMA kernels `TF_DSV41_FP8_ACC16`, `roce_bulk` 4-slot 1 MiB pipeline +
16-CTA grid + overlapped self-copy + pinned proxy, 512-thread `mhc_pf::site_finish_kernel` at `98,752 B` dynamic SMEM,
opt-in per-row FP8 E4M3FN split mHC collectives `TF_DSV41_MHC_PF_FP8_COMM`, interleaved Engram `RecordMap` + shard-only
`FastMod` hashing + lazy persistent `WorkerPool`/radix sort/SIMD decode/fused settle + `io_uring` `4096` depth probe +
async bulk `Gate.issue`, and decode `x3ld` LPT reverse-ID dispatch + `PD=2` at `R=1` on `sms >= 128` + `x3ld_epi`
parity fixes + explicit `TF_DSV41_DENSE3_MINB4` precedence over `LIN2_CLUSTER` at `M <= 8` + bounded `mhc_cuda` parallel
tail waiters + adaptive non-fused `x3ld` gate/up `SK` at `R >= 8` on `sms >= 128`), clean-room Apache-2.0 Wave 10.1
Zig-only CPU-affinity fixes `0107`–`0108` (`roce_bulk` proxy CPU selection avoids both `roce_cpu` and resolved
`TF_TP_PLAN_PIN` with unpinned fallback when fewer cores remain, and Linux Engram `WorkerPool` restores the saved
pre-pin allowed CPU mask minus recorded `plan`/`roce`/`bulk` pinned cores when at least 2 CPUs remain), clean-room
Apache-2.0 Unified Wave 11 `0109`–`0119` (`Session.open` `errdefer` `clearPinned(.roce/.bulk)` fix, Wave 11A bit-exact
`x3gm_fp8_gu_v2` L2-cached weights/spill removal + `pfdense_fp8` interleaved unpack + `x3gm_fp8_dn_v2` wide `BM=128`
`BN=256` `K_STEP=128` path, Wave 11B `attn_pf` `pf_deq2_ue8m0` + 512-thread `Q`-in-regs `87,296 B` + native CUDA
`tf_dsv41_stream_topk_rb4` gated by existing `TF_DSV41_ATTN_PF_CUDA` / `TF_DSV41_STREAM_RB=4` + bit-exact
`top_positions_kernel` `42,016 B` static SMEM key cache, and Wave 11C `roce_bulk` 8-slot ring/dedicated ack QP/cache-line
ctrl/unrolled copies + bit-exact `mhc_pf::site_finish_kernel` coalesced `fn` loads/balanced warps/42-barrier `POST=1`
store + opt-in fused FP8 `roce_all_gather_fp8_bf16` under `TF_DSV41_MHC_PF_FP8_COMM`), clean-room Apache-2.0
Unified Wave 12 `0120`–`0127` (Wave 12A revert of `0114` back to `0113` 256-thread / `88,832 B` `attn_pf` while keeping
shared PTX helpers for `0115` + `top_positions_kernel` `sm_121` `.usage` refresh to `50r` / `42,016 B`, Wave 12B
bit-exact `x3gm_fp8_dn_v2` live-range trim `8/8/220 -> 8/4/4 B` + running-pointer double-buffered `x3gm_fp8_gu128.cuh`
`0/0/0` + register-cached `rot_quant_fast.cuh` `K <= 5120`, and Wave 12C bit-exact `roce_reduce_scatter_f32` spill
removal + opt-in fused FP8 TP=2 mailbox all-gather `tp_mailbox_gather_fp8_bf16` under `TF_DSV41_MHC_PF_FP8_COMM`
requiring `tp_mailbox.fatbin` rebuild on bare-metal builds + `common/cp_async.cuh` `ld_nc` wrapper reuse), clean-room
Apache-2.0 Unified Wave 12.1 `0128`–`0129` (two bit-exact `sm_121` regression reverts with zero `.zig`/`mailbox.cu`
changes: `0128` reverts `0113` in `attn_pf.cuh` back to pre-`0113` 256-thread / `88,832 B` while keeping the seven
shared PTX helpers for `0115`, reclaiming `+723.98 ms` in `tf_dsv41_attn_pf_comp`; `0129` reverts `0124` in
`x3gm_fp8_decode.cuh` only, restoring `tf_dsv41_x3gm_rot_quant_e4m3_bf16` to `40r` / `32 B` / `0-0-0` to reclaim
`+330.13 ms` while keeping `rot_quant_fast.cuh` in `pfdense_fp8.cuh` for `pfd_rot_quant2_e4m3`), clean-room
Apache-2.0 Unified Wave 13 `0130`–`0138` (Wave 13A `C1` fused `wo_a.0..3` `rot_quant_e4m3` in `attn_pf_{comp,swa}`
epilogue at `88,832 B` dynamic SMEM under `TF_DSV41_ATTN_PF_CUDA` + `TF_DSV41_PF_DENSE_FP8` + `C2` native CUDA
dual-RMSNorm `tf_dsv41_attn_rms2` `128t` / `0 B` SMEM under `TF_DSV41_ATTN_PF_CUDA`; Wave 13B `C3` `route_tc_kernel`
`64x128x64` `256t` / `49,152 B` SMEM `cp.async.cg` double-buffered with `router_tc_chunk=8064` + 8-warp/CTA
`select_row_kernel` `256t` + `C4` fused FP32 `swiglu` in `tf_dsv41_pfd_swiglu_rot_quant_e4m3` omitting `L.sh.act` +
`C6b` `pfdense_fp8` `cs_out` threshold `128 -> 16 MiB` when `0 < L2 <= 24 MiB`; Wave 13C `C5` exact `u128`
area-balanced `IDX_SPLIT` cut + `C6a` `roce_bulk` `32`-CTA grid / `128t`/row `Fp8GatherOp::stage` + `C6a-opt`
`default_slot_bytes` `1 -> 2 MiB` + `C6c` deterministic multi-CTA `tf_dsv41_x3gm_plan_{hist,scan,scatter}` with
`100,352 B` lazy scratch), and clean-room Apache-2.0 Unified Wave 14 `0139`–`0145` (Wave 14A `C7a` BF16 `L.sh.y` via
`tf_dsv41_x3gm_combine_add_bf16_sy` + `C7b` BF16 `L.sh.g`/`L.sh.u` via `tf_dsv41_pfd_swiglu_rot_quant_e4m3_bf16` under
existing `TF_DSV41_PF_DENSE_FP8` on eligible `k == 1` shapes, both KL-gated, + `pfdenseSwigluRotQuant` stride/`suh` and
`Seg.swigluProj` row-shape validation `0141`; Wave 14B `C8` plain FP8 `m16n8k32` MMA in `tf_dsv41_stream_topk_rb4` via
`common/fp8_mma.cuh` with per-`(row, head)` E4M3 `QI` quantization under existing `TF_DSV41_ATTN_PF_CUDA` +
`TF_DSV41_STREAM_RB=4`, KL-gated, + `C1-opt` `0-ULP` `attn_pf.cuh` `pf_store_rot_quant` epilogue optimization with
`cp16`/`cp8` `suh` prefetch, `pf_swz512`, `pf_rot128x2`, register `h_reg[16]`/`max.f16x2`, and hoisted `evict_pol` +
`router_tc.cuh` explicit `__syncthreads()` before aliasing `as` in `if (a.select)` `0144`; Wave 14C `C9` `0-ULP`
warp-specialized 2-tile ping-pong `dsv41_mhc_pf::site_finish_kernel` cutting dynamic barriers `42 -> 22` at `98,144 B`
SMEM; `C10` `wo_a -> wo_b` `pfd_rot_quant_e4m3` intentionally skipped after exact DRAM byte-math proof), and
clean-room Apache-2.0 Wave 14.1 `0146` (Zig-only VL workspace fix: plans non-FP8 `< 128`-row fallback roles `s.ex.xg`,
`L.sh.act`, `s.pf.xh` in `planWorkspace` and `planPrograms`, plus `image_rows=0` under `PF_OVERLAP >= 2`, fixing
`error.Unbound` on mixed multi-page vision PDFs under `TF_DSV41_BIAS_VL=1` + `GM_FP8=1` + `PF_DENSE_FP8=1` with `0 B`
extra `k4~` workspace under `TF_DSV41_PF_WS_SHARE=1`), and clean-room Apache-2.0 Wave 14.2 `0147` (Zig-only AOT
prefill tail scan fix: scans 1-row short prefill tails across `[1, limit]` in `aot_needs.enumeratePrefill` so high-context
`_dtopk` `RATIO=1/2` `MODE=0` and all four `RATIO=1` `MODE=2` variants are enumerated under `TF_DSV41_ATTN_PF_CUDA=1` +
`TF_DSV41_STREAM_RB=4` + `TF_DSV41_INDEX_BOUND=1`; zero new env flags; zero `.cu`/`mailbox.cu` changes — `0126` stays
in `0001`–`0147` so pre-Wave-12 bare-metal builds must rebuild
`tp_mailbox.fatbin`, while Wave 12/12.1/13 hosts can reuse it; verified on `2x DGX Spark` (`sm_121`) and
`2x NVIDIA RTX PRO 6000 Blackwell Max-Q` (`sm_120`, `TP=2`, `300 W` cap; both summaries below), while `sm_90` remains
unverified; historical notes below describe the earlier `f212eeabd` pin), fetched from
[`config/tensorfold.repo`](../config/tensorfold.repo), and applies this recipe's patch series over it:
[`patches/`](../patches/) `0001` to the number in [`config/tensorfold.patches`](../config/tensorfold.patches), in
order, with `git am`. The result must be the engine tree in [`config/tensorfold.tree`](../config/tensorfold.tree), or
the build stops. The Docker build resolves and verifies the commit, applies the series, builds the `dsv41-serve` target
with both CUDA runtime and DeepSeek family images, and installs `tensorfold-dsv41` and `tf-dsv41`. The image carries
the upstream commit as `org.tensorfold.revision` and the tree as `org.tensorfold.tree`, and the launcher refuses an
image whose labels differ from the two files. The older native export stays in `engine/zig` solely to preserve the
existing generator/reference dependencies pending their equivalence audit.

Wave 9.1 release polish promotes the verified engine defaults in the two example profiles while keeping the engine's
own unset defaults unchanged: both [`config/prod-zig-rtx-pro6000-tp2.env.example`](../config/prod-zig-rtx-pro6000-tp2.env.example)
and [`config/prod-zig-flash1214.env.example`](../config/prod-zig-flash1214.env.example) enable
`TF_DSV41_ATTN_PF_CUDA=1` (float64 `KL(P||Q)` pass: `0.024992 <= 0.025` all, McNemar `p=0.155`, `0.001203` assistant,
`100.000%` top-5 assistant), `TF_DSV41_GM_FP8_V2=1` (bit-identical to `TF_DSV41_GM_FP8`, no-op unless
`TF_DSV41_GM_FP8=1`), `TF_DSV41_MHC_PF_FUSED=1`, `TF_DSV41_MHC_PF_SPLIT=1`, `TF_DSV41_PREFETCH_AHEAD=1`, and
`TF_DSV41_STREAM_RB=4`, with `TF_DSV41_PF_OVERLAP=0`, `TF_DSV41_X3LD_EPI=0`, `TF_DSV41_ROUTER_SK=0`, and
`TF_DSV41_X3LD_GU_SK=0` pinned explicitly. The `2x DGX Spark` profile also sets `TF_DSV41_PF_TBO=0`,
`TF_TP_ROCE_CPU=auto`, and `TF_DSV41_PF_KEEP_WS=1` (`2,036 MiB`/rank retained at 4K default, `3,002 MiB`/rank at 8K
in Wave 14 with opt-in FP8/TC [`−114 MiB` vs Wave 13, `−150 MiB` vs Wave 12.1]; safe at `TF_DSV41_POOL_TOKENS=1200000`
with `~26 GiB` free/rank — disable before raising `POOL_TOKENS` to `4M` without checking headroom). In Wave 14, the
`2x NVIDIA RTX PRO 6000 Blackwell Max-Q` (`sm_120`, `TP=2`) profile also promotes strictly bit-exact
`TF_DSV41_MHC_DEFER_AT=0` after ABBA verification across every decode `calib` row count and `32K`/`200K` prefill.
`TF_DSV41_PF_8K`, `TF_DSV41_DENSE3_MINB4`, lossy FP8 prefill flags (`TF_DSV41_GM_FP8`, `TF_DSV41_PF_DENSE_FP8`,
`TF_DSV41_RG_TC`), `TF_DSV41_FP8_ACC16` (default OFF), `TF_DSV41_MHC_PF_FP8_COMM` (default OFF in both example profiles;
verified opt-in on `2x DGX Spark` `sm_121` at `5,664.4 tok/s` @ `131K` with `65K` assistant KL `0.004405` and on
`2x NVIDIA RTX PRO 6000 Blackwell Max-Q` `sm_120` at `17,481.2` srv @ `32K` / `17,436.8` srv @ `200K` [`17,697.3` srv
with `DEFER_AT=0`], `64/64` exact `kl_long12k`, `kl_probe` `mean_KL=0.002431`), and `TF_DSV41_PF_KEEP_WS` on
`2x NVIDIA RTX PRO 6000 Blackwell Max-Q` remain opt-in.

## Verified Wave 14 Spark Results (`2x DGX Spark`, `sm_121`, `0001`–`0145`)

Unified Wave 14 (`0001`–`0145` over upstream TensorFold `1ce28b9630`, tree `096ad4add119600369d4cfd25358fd254f95849a`,
100% clean-room Apache-2.0 with zero AGPL-3.0-only code) was built with Zig `0.17.0` (`ReleaseFast`, `-Dsm=121`) and
`nvcc 13.0.88` on `2x NVIDIA DGX Spark` (GB10, 48 SMs, 24 MiB L2, 121 GiB unified LPDDR5x/rank, dual-rail 200GbE
ConnectX-7 RoCE v2, CUDA 13.3 forward compat, `DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` + `1214` Engram):

- **Contracts, `ptxas -v`, AOT & cluster health:** `tf-cuda-test kernel-contract-limits` (`sm_121`) passed
  **`2,745 / 2,745`** (`FAIL=0`, `0` spills on all changed/new Wave 14 kernels); `aot-needs` passed `3/3` against the
  Wave 6 union AOT bundle (`aot.json` MD5 `480601b7144d023157fd067012f2ece3`). Across all serving, `nsys`, KL, and
  release-gate runs: **`bad=0 / ew=0 / errors=0`**, `VmSwap=0`, and **`31,551` Engram gate rounds / `0` failed**
  (`4,621` core + `26,930` release gates).
- **`speed.py` (`SLOTS=8, ROWS_CAP=64`, `auto/auto` CPU pinning, `2100 MHz` cap; receipts in [`results/wave14-spark/`](../results/wave14-spark/)):**
  - Default `w14-win` (`TF_DSV41_MHC_PF_FP8_COMM=0`, `ATTN_PF_CUDA=1`, `STREAM_RB=4`, 8K FP8/TC prefill; [`w14-win-speed.json`](../results/wave14-spark/w14-win-speed.json) vs [`w13-win-speed.json`](../results/wave14-spark/w13-win-speed.json)): `8K`
    **`4,239.2`** (`4,322.1` srv, `1.985 s`), `32K` **`5,367.8`** (`5,416.2` srv, `6.205 s`), `131K` **`5,407.5`**
    (**`5,437.6`** srv, `24.606 s`, **`+3.21%`** vs Wave 13 / **`+29.46%`** vs Wave 9.1); `decode`
    `101.41 / 53.91 / 48.47 tok/s` (code/mia/prose); `multi.4` `183.62 / 129.22 / 115.44`; `multi.8`
    `239.92 / 182.04 / 160.59`; 8K workspace dropped `3,116 -> 3,002 MiB` allocated (**`−114 MiB`** exact from `C7a+C7b`).
  - Opt-in `w14-fp8comm` (`TF_DSV41_MHC_PF_FP8_COMM=1`; [`w14-fp8comm-speed.json`](../results/wave14-spark/w14-fp8comm-speed.json) vs [`w13-fp8comm-speed.json`](../results/wave14-spark/w13-fp8comm-speed.json)): `8K` **`4,378.0`** (`4,465.9` srv, `1.915 s`), `32K`
    **`5,600.9`** (`5,653.9` srv, `5.934 s`), `131K` **`5,664.4`** (**`5,697.4`** srv, `23.481 s`, **`+4.75%`** vs
    `FP8_COMM=0`, **`+3.07%`** vs Wave 13, **`+35.61%`** vs Wave 9.1).
  - **Decode `ms/rd`, `tok/rd`, and rep spread (`w13-win` vs `w14-win`):** `bench/speed.py` runs `decode` at `T=0`
    (greedy) with a fresh per-run `--salt` variation tag (`a8a4605d` in W13 vs `849ecdf4` in W14), so each run and rep
    follows a different 256-token trajectory with different DSpark acceptance (`tok/rd`) and adaptive draft length
    (`drafted/rd`). Wave 14 (`0139`–`0145`) is prefill-only, and decode `calib` is flat (`v1/v8/v16/draft` `21.944 /
    39.367 / 62.775 / 3.693 ms` vs W13 `21.905 / 40.174 / 63.095 / 3.761 ms`). The `mia` (`−4.19%`) and `prose`
    (`−4.47%`) `tok/s` drops track lower salted `tok/rd` (`−4.81%` and `−5.85%`), while `code` rose `+6.03%` on `+5.20%`
    `tok/rd`. Server per-round latency (`ms/rd = server.seconds * 1000 / server.rounds`) is lower in W14 on all three
    domains (with `mia`/`prose` also reflecting slightly shorter adaptive draft windows; W12.1 control `ms/rd`: `38.83 /
    31.20 / 30.56 ms/rd` at `3.981 / 1.600 / 1.529 tok/rd`):

    | Domain | W13 `tok/s` (reps) | W14 `tok/s` (reps) | W13 `tok/rd` (reps, `acc`, `drafted/rd`) | W14 `tok/rd` (reps, `acc`, `drafted/rd`) | W13 `ms/rd` (reps) | W14 `ms/rd` (reps) |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | `code` | `95.64` (`94.78 / 96.50`) | `101.41` (`104.90 / 97.92`, `+6.03%`) | `3.633` (`3.556 / 3.710`, `0.691`, `3.81`) | `3.822` (`3.879 / 3.765`, `0.729`, `3.89`, `+5.20%`) | `38.29` (`37.78 / 38.79`) | `38.04` (`37.29 / 38.78`, `−0.65%`) |
    | `mia` | `56.27` (`58.33 / 54.21`) | `53.91` (`53.58 / 54.24`, `−4.19%`) | `1.758` (`1.842 / 1.673`, `0.456`, `1.66`) | `1.673` (`1.684 / 1.662`, `0.425`, `1.59`, `−4.81%`) | `31.38` (`31.76 / 31.00`) | `31.17` (`31.57 / 30.78`, `−0.67%`) |
    | `prose` | `50.74` (`53.19 / 48.29`) | `48.47` (`49.72 / 47.23`, `−4.47%`) | `1.547` (`1.631 / 1.463`, `0.378`, `1.44`) | `1.457` (`1.506 / 1.407`, `0.353`, `1.29`, `−5.85%`) | `30.59` (`30.78 / 30.40`) | `30.12` (`30.38 / 29.86`, `−1.54%`) |
- **1:1 `nsys` `143,624`t cold prefill (`18,724` kernels, `0` throttle):** `w14-fp8comm` GPU kernel sum dropped
  `26,326.69 -> 25,542.73 ms` (**`−783.96 ms` / `−2.98%`**, `99.45%` busy): `C8` `tf_dsv41_stream_topk_rb4`
  `−336.11 ms` (`−24.68%`), `C7a+C7b` `−256.72 ms` (`combine_add_bf16_sy` `−106.63 ms`, `pfd_swiglu_rot_quant_e4m3_bf16`
  `−55.75 ms`, `pfd_fp8_256_k12` `−82.10 ms`, `pfd_fp8_256_lanes_k10` `−12.24 ms`), `C1-opt` `−130.70 ms`, and `C9`
  `−104.80 ms`. `w14-win` GPU kernel sum dropped `27,623.54 -> 26,790.37 ms` (**`−833.17 ms` / `−3.02%`**).
- **KL & exactness gates (`C7a`, `C7b`, `C8`) — PASS:** Bit-exact core (`ATTN_PF_CUDA=0, FP8_COMM=0`) matched **`13/13`**
  against Waves 4B–13 and `4/4` odd/multi-chunk. Autoregressive `21,343`t `long12k` greedy (`RB=4` vs `RB=2`) achieved
  exact text match (`69` tokens, `aligned_top20_kl = 0.000161`). Dedicated `3 × 12,800`t `long12k` float64 `score-raw` KL
  (`C8` isolated, `RB=4` vs `RB=2`) measured **`0.000939`** at `pos >= 8192` (`top5 100.00%`, `26×` below `0.025`). Full
  `65,716 / 42,798`t float64 `score-raw` KL passed on all 9 pairs (`assistant_turn_mask <= 0.025`): `winref vs ref`
  `0.004017`, `arm2/3 vs ref` `0.004043` (McNemar `p=0.290`), `arm4 vs arm3` **`0.004405`** (McNemar `p=0.086`),
  `arm4 vs ref` `0.004910`.
- **Release gates (`w14-win`, `SLOTS=32, ROWS_CAP=128`, `TF_DSV41_MHC_PF_FP8_COMM=0`) — ALL PASS:**
  - `SLOTS=32` `multi x32` live: `code` **`325.08`** (`299.90` wall), `mia` **`253.51`** (`246.36` wall), `prose`
    `224.02` (`218.26` wall); parallel tools **`5/5 PASS`**.
  - `after128k` + `163K` needle: `183K` (`T=0.7`) **`5,286.0 / 5,314.9 tok/s`** (`34.5 s` TTFT), `270K` (`T=0.7`)
    **`5,204.0 / 5,201.1 tok/s`** (`51.9 s` TTFT), `270K` (`T=0.0`) **`5,204.2 / 5,186.5 tok/s`**; `163K` cold needle
    retrieval **`3/3 PASS`** (`exact=True` at depths `0.1 / 0.5 / 0.9`, `5,293.1 / 5,335.6 / 5,321.4 tok/s`).
  - `BetterBench 0.6.1`: **`274/274` OK**; new cold-prefill records at all 6 depths (`2K` `2,728.4`, `8K` `4,459.8`,
    `16K` `4,824.7`, `32K` `5,231.2`, `64K` `5,403.2`, `131K` **`5,386.0 tok/s`** in `17.865 s`); weighted decode
    `77.0 tok/s` (`354 ms` TTFT p50, `78.3 ms` update p99); concurrency `c=32` **`153.8 agg tok/s`** (`77.5 s` wall).
  - Vision multimodal (`scripts/vision/vision_encoder.py`): **`ALL_WAVE4A_CHECKS_PASSED`** (`CAT 111` cold `2.004 s`,
    warm prefix-cache HIT `0.337 s` / `5.95×` faster, `DOG 999` isolated `1.152 s`).
- **Unverified / excluded scope:** `sm_90` live build/benchmarks remain **`UNVERIFIED`**; `TF_DSV41_FP8_ACC16=1` and
  `TF_DSV41_X3LD_EPI=1` remain excluded/off. Pre-Wave-12 bare-metal builds must rebuild `tp_mailbox.fatbin` (for patch
  `0126`); Wave 12/12.1/13 hosts can reuse it.

## Verified Wave 14 `sm_120` Results (`2x NVIDIA RTX PRO 6000 Blackwell Max-Q`, `TP=2`, `0001`–`0145`)

Unified Wave 14 (`0001`–`0145` over upstream TensorFold `1ce28b9630`, tree `096ad4add119600369d4cfd25358fd254f95849a`)
was built and verified on `2x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120`, `97,887 MiB` VRAM
each, `300 W` cap, PCIe Gen5 x16 P2P NODE, `DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`, `D = 5120`, `L = 40`,
`TF_TP_WORLD=2`, `TF_COMM_BACKEND=mailbox`, `TF_DSV41_CONTEXT=1048576`, `nvcc 13.0`, `cuBLAS 13.6.0.2`, `NCCL 2.28.9`,
CUDA Driver `610.57.04` / API `13.3`):

- **Build & contracts (`sm_120`):** **`LIBPROOF PASS`**, `aot-needs` = **`495,426` programs / `107` variants** (`0`
  missing; down from `108` as `0131` replaces Triton `_rms2` with native CUDA `tf_dsv41_attn_rms2`),
  `kernel-contract-limits` (`sm_120`) = **`1,926 PASS / 0 FAIL / 2 RED`**, **`0 dsv41 stale`**.
- **Headline prefill speed (`W14-full-8k` & `W14-fp8comm-8k`):**
  - `W14-full-8k` (`ATTN=1, RB=4, 8K, FP8_COMM=0`): `5K` `12,437.3` srv (`0.437 s` TTFT), `8K` `12,985.5` srv
    (`0.660 s` TTFT), `32K` **`17,007.1` srv / `16,764.9` wall** (`1.982 s` TTFT, **`+7.7%`** vs Wave 11 `15,792.6`,
    **`+21.3%`** vs Wave 9.1 `14,018.1`), `200K` **`17,053.3` srv / `16,892.6` wall** (`12.301 s` TTFT, **`+9.6%`** vs
    Wave 11 `15,556.9`, **`+24.7%`** vs Wave 9.1 `13,674.0`).
  - `W14-fp8comm-8k` (opt-in `TF_DSV41_MHC_PF_FP8_COMM=1`): `5K` `12,547.8` srv (`0.432 s` TTFT), `8K` `13,460.1` srv
    (`0.635 s` TTFT), `32K` **`17,481.2` srv / `17,226.5` wall** (`1.932 s` TTFT, **`+2.8%`** vs `W14-full-8k`,
    **`+10.7%`** vs Wave 11, **`+24.7%`** vs Wave 9.1), `200K` **`17,436.8` srv / `17,264.7` wall** (`12.034 s` TTFT,
    **`+2.2%`** vs `W14-full-8k`, **`+12.1%`** vs Wave 11, **`+27.5%`** vs Wave 9.1).
  - ABBA with promoted `TF_DSV41_MHC_DEFER_AT=0` (`B1`/`B2` mean on `W14-fp8comm-8k`): `32K` **`17,505.6` srv**
    (`+0.47%`), `200K` **`17,697.3` srv / `17,517.4` wall** (`11.86 s` TTFT, peak rep **`17,791.9` srv**).
- **`0126` fused mailbox FP8 all-gather proof (`sm_120`):** `nsys` kernel trace on `W14-fp8comm-8k` (`8,314`-tok
  prefill) confirms **`tp_mailbox_gather_fp8_bf16` executed `80` times** (`50.502 ms`, `631.3 µs` avg = `40` layers ×
  `2` mHC collectives) with **`0` `quant_row_e4m3_kernel`** and **`0` `dequant_row_e4m3_kernel`** launches. In `32K`
  eager profiling, `glue.mhc_swap` + `glue.mhc_gather_out` dropped from `298.91 ms` (Wave 11) / `296.94 ms`
  (`W14-full-8k`) to **`209.47 ms`** (**`−87.47 ms` / `−29.5%`** vs `W14-full-8k`; **`−89.44 ms` / `−29.9%`** vs Wave
  11), raising effective BF16 PCIe bandwidth from `45.77 GB/s` uni (`91.53 GB/s` bi) to **`64.73 GB/s` uni
  (`129.46 GB/s` bi)** (`32.47 GB/s` uni / `64.93 GB/s` bi wire at `1.994×` compression).
- **`32K` eager profile (`TF_DSV41_PROFILE`, `GRAPHS=0`, Rank 0) vs Wave 11:**
  - Total `gpu_ms`: `W11-full-8k` `2,247.44 ms` (`1,987.51 ms` excl. Engram) → `W14-full-8k` `2,170.75 ms`
    (**`1,835.78 ms`** excl. Engram, **`−151.73 ms` / `−7.6%`** vs W11) → `W14-fp8comm-8k` `2,065.34 ms`
    (**`1,776.20 ms`** excl. Engram, **`−211.31 ms` / `−10.6%`** vs W11, `−59.58 ms` vs `W14-full-8k` excl. Engram).
  - Key op deltas (`W11 8K` → `W14-full 8K` → `W14-fp8comm 8K`): `pfdense_v1.gemm_fp8 + gemm_fp8_pre` `443.24` →
    `420.36` (`−5.2%`) → `425.31 ms`; `tf_dsv41_attn_cuda_v1.pf` `282.86` → `244.41` (`−13.6%`) → `249.77 ms`;
    `glue.mhc_swap + glue.mhc_gather_out` `298.91` → `296.94` → **`209.47 ms`** (`−29.5%` / `−29.9%`);
    `tf_dsv41_router_gemv_v2.route` `44.03` → **`19.21 ms`** (`−56.4%`) → `19.76 ms`; `_rms2` → `attn_cuda_v1.rms2`
    `20.29` → **`2.01 ms`** (`−90.1%`) → `2.07 ms`; `glue.gm_plan` `17.95` → **`1.88 ms`** (`−89.5%`) → `1.95 ms`;
    `tf_dsv41_attn_cuda_v1.stream_topk` `18.62` → **`14.79 ms`** (`−20.6%`) → `15.15 ms`;
    `tf_dsv41_x3gm_v1.combine_add_bf16` `40.66` → **`33.43 ms`** (`−17.8%`) → `33.29 ms`;
    `tf_dsv41_mhc_pf_v1.fused` `105.41` → **`101.31 ms`** (`−3.9%`) → `101.87 ms`;
    `tf_dsv41_pfdense_v1.rot_quant2` `24.76` → **`20.59 ms`** (`−16.8%`) → `21.09 ms`; `glue.ix_gather` `6.05` →
    **`2.85 ms`** (`−52.9%`) → `2.77 ms`; `glue.swiglu` → `+ swiglu_rot_quant` `4.25` → **`2.52 ms`** (`−40.7%`) →
    `2.55 ms`.
- **Quality & float64 `KL(P||Q)` gates — PASS:**
  - `kl_probe.py` (`W14-base-4k` vs `W11-base-4k`): `298/299` (`99.7%`) top-1, `299/299` (`100.0%`) top-5,
    `mean_KL = 0.000688`, `p95_KL = 0.001250`.
  - `kl_probe.py` (`W14-fp8comm-8k` vs `W14-full-8k`): `238/240` (`99.2%`) top-1, `240/240` (`100.0%`) top-5,
    `mean_KL = 0.002431`, `p95_KL = 0.014788`; `3/3` `sanity.py` greedy SHAs identical.
  - `kl_long12k.py` (`12,222` tok, `C8` FP8 MMA `stream_topk_rb4`): **`64/64` (`100.0%`) top-1 exact** on all pairs
    (`W14-full-8k` vs `W14-base-4k` `mean_KL = 0.000922`; `W14-fp8comm-8k` vs `W14-full-8k` `mean_KL = 0.002319`;
    `W14-fp8comm-8k` vs `W14-base-4k` `mean_KL = 0.002243`).
- **Workspace VRAM (`C7a+C7b`):** 8K prefill workspace dropped from `3,989 -> 3,467 MiB` (W11) to **`3,713 -> 3,191 MiB`**
  (**`−276 MiB`**), runtime allocated **`3,152 -> 3,002 MiB`** (**`−150 MiB`**), `vram_ready = 86,996 MiB` (`−36 MiB`),
  `fb_max = 90,244 / 90,248 MiB` (**`−152 / −148 MiB`**; ABBA `90,186 MiB`).
- **Decode `calib` (ms, `min`) & `TF_DSV41_MHC_DEFER_AT=0` ABBA verdict:**
  - `W14-full-8k`: `v1 7.351 / v2 8.234 / v4 9.386 / v8 12.080 / v12 14.560 / v16 16.565 / draft 1.198` (`dec.code`
    `350.0`, `dec.mia` `175.1`).
  - `W14-fp8comm-8k`: `v1 7.338 / v2 8.235 / v4 9.524 / v8 12.211 / v12 14.614 / v16 16.637 / draft 1.197` (`dec.code`
    `380.5`, `dec.mia` `172.3`).
  - ABBA `TF_DSV41_MHC_DEFER_AT=0` (`B` mean vs `A` mean on `W14-fp8comm-8k`): strictly bit-exact, wins every row count
    (**`v1 7.296 [−0.86%] / v2 8.191 [−0.56%] / v4 9.396 [−0.47%] / v8 12.087 [−0.80%] / v12 14.534 [−0.60%] / v16 16.601 [−0.18%] / draft 1.191 [−2.38%]`**),
    `32K 17,505.6 (+0.47%)`, `200K 17,697.3 (+0.20%)` — promoted to `TF_DSV41_MHC_DEFER_AT=0` in
    [`config/prod-zig-rtx-pro6000-tp2.env.example`](../config/prod-zig-rtx-pro6000-tp2.env.example).

## The patch series

The current Unified Wave 14.2 stack applies [`patches/`](../patches/) `0001`–`0147` (`147` clean-room Apache-2.0 commits,
zero AGPL-3.0-only code) onto upstream TensorFold [`config/tensorfold.rev`](../config/tensorfold.rev)
(`1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`), producing the verified tree in
[`config/tensorfold.tree`](../config/tensorfold.tree) (`359ce1f32bcbc15b6f71529b8cb1f83e9dac9451`):

- **`0001`–`0032`:** Base `1214` Spark serving stack over `1ce28b9630` — EXL3 L2 eviction hints (`0001`), ported
  `sm_121` `x3gm` v3 defaults / idle RoCE CQ skip / zero-spill `x3ld` / in-place `dense3` (`0002`–`0003`), L2-cached
  `pfdense` trellis loads (`0004`), `IDX_SPLIT`/`IDX_IOTA`/rotation folds/lifetime-checked scratch (`0005`–`0008`),
  priced copy-drafter & OpenAI `prediction` copy-drafting (`0009`, `0018`, `0022`), full-vocab Gumbel-max sampler
  (`0010`, `0019`), dual-HCA `BulkChannel` RoCE (`0011`, `0029`), streaming top-k & BF16 TC router (`0012`, `0016`),
  `SLOTS=32`/`ROWS_CAP=128` (`0017`, `0020`, `0026`–`0027`), E4M3 TC `pfdense_fp8` (`0021`), `1214` grounding markers,
  logprobs, `score-raw`, CUDA `image_url` vision bridge, and image-aware prefix caching (`0023`–`0025`, `0028`,
  `0030`–`0032`).
- **`0033`–`0036` (Wave 4B):** Zero-spill `pfdense_fp8` L2 hints, 8K prefill workspace, E4M3 TC routed-MoE `x3gm_fp8`,
  and `-Dsm` forwarding into `dsv41_images.zig`.
- **`0037`–`0045` (Waves 5A / 5D):** Opt-in Engram decode dedup, tokenizer memo, `TF_TP_ROCE_CPU=auto`, JSON copy
  line-number stripping, and CUDA/NVFP4 safety guards.
- **`0046`–`0067` (Waves 6A–6E):** RoCE bulk/plan/graph polish and prefill/decode kernel refinements.
- **`0068`–`0075` (Waves 7A–7C):** `x3gm_fp8` BF16 down/combine & `BM=128` `TF_DSV41_GM_FP8_V2`, fused/split prefill
  mHC (`TF_DSV41_MHC_PF_FUSED`/`_SPLIT`), `pfdense_fp8` `BM=256`, and `TF_DSV41_PF_KEEP_WS`.
- **`0076`–`0083` (Waves 8A–8D):** Parallel `router_gemv` & opt-in split-K, `x3ld` expert-grouped grid, native CUDA
  prefill attention `TF_DSV41_ATTN_PF_CUDA`, and `x3gm_fp8_*` spill fix.
- **`0084`–`0091` (Waves 9A–9.1):** `x3gm_fp8` `kloop` scalarization, deferred Engram read-ahead (`TF_DSV41_PREFETCH_AHEAD=1`)
  & 8-thread LUT decode, `x3ld` guards, and `TF_DSV41_DENSE3_MINB4`.
- **`0092`–`0108` (Waves 10A–10.1):** `x3gm_fp8_dn_v2`, `pfdense_fp8` 32-bit `FastLanes` unpack, opt-in `TF_DSV41_FP8_ACC16`,
  `roce_bulk` pipelining, 512-thread `mhc_pf::site_finish_kernel`, opt-in `TF_DSV41_MHC_PF_FP8_COMM`, persistent Engram
  `WorkerPool`, decode `x3ld` polish, and `auto/auto` CPU-affinity fixes (`0107`–`0108`).
- **`0109`–`0119` (Wave 11):** `Session.open` pin-cleanup fix, `x3gm_fp8` L2 weights & wide `BM=128/BN=256` `dn_v2`,
  native CUDA `tf_dsv41_stream_topk_rb4` & `top_positions_kernel` SMEM cache, `roce_bulk` 8-slot ring, coalesced
  `site_finish_kernel`, and fused FP8 `roce_all_gather_fp8_bf16`.
- **`0120`–`0129` (Waves 12 / 12.1):** `x3gm_fp8_dn_v2` live-range trim & running-pointer `x3gm_fp8_gu128.cuh`,
  `roce_reduce_scatter_f32` spill fix, fused FP8 TP=2 mailbox all-gather `tp_mailbox_gather_fp8_bf16` (`0126`, requires
  `tp_mailbox.fatbin` rebuild on pre-Wave-12 bare-metal hosts), and two `sm_121` regression reverts (`0128`–`0129`).
- **`0130`–`0138` (Wave 13):** Fused `wo_a.0..3` `rot_quant_e4m3` in `attn_pf`, native CUDA `tf_dsv41_attn_rms2`,
  `64x128x64` `route_tc_kernel` & vectorized `select_row_kernel`, fused `swiglu_rot_quant_e4m3`, 16 MiB `cs_out`, exact
  `u128` `IDX_SPLIT`, 32-CTA / 2 MiB-slot `roce_bulk`, and deterministic multi-CTA `x3gm_plan_{hist,scan,scatter}`.
- **`0139`–`0145` (Wave 14):** BF16 shared-expert `L.sh.y` (`0139`, `C7a`) & `L.sh.g`/`L.sh.u` (`0140`, `C7b`) under
  `TF_DSV41_PF_DENSE_FP8`, stride/shape validation (`0141`), FP8 `m16n8k32` MMA in `tf_dsv41_stream_topk_rb4` (`0142`,
  `C8`), `attn_pf` `pf_store_rot_quant` epilogue optimization (`0143`, `C1-opt`), `router_tc` `__syncthreads()` (`0144`),
  and 2-tile ping-pong `site_finish_kernel` (`0145`, `C9`).
- **`0146` (Wave 14.1):** Plan non-FP8 `< 128`-row fallback roles (`s.ex.xg`, `L.sh.act`, `s.pf.xh`) in
  `forward_prefill_k4.planWorkspace` and `forward_prefill.planPrograms` (plus `image_rows=0` under `PF_OVERLAP >= 2`),
  fixing `error.Unbound` on mixed multi-page vision PDFs under `BIAS_VL=1` + `GM_FP8=1` + `PF_DENSE_FP8=1` (`0 B` extra
  `k4~` workspace under `TF_DSV41_PF_WS_SHARE=1`, Zig-only).
- **`0147` (Wave 14.2):** Scan 1-row short prefill tails across `[1, limit]` in `aot_needs.enumeratePrefill` before
  `promptPasses`, ensuring Wave 14 AOT bundles enumerate every high-context `_dtopk` variant (`RATIO=1/2` `MODE=0` and
  all four `RATIO=1` `MODE=2` mod-16/128 residues) under `TF_DSV41_ATTN_PF_CUDA=1` + `TF_DSV41_STREAM_RB=4` +
  `TF_DSV41_INDEX_BOUND=1` (Zig-only).
- **`0148` (opt-in `TF_DSV41_TAIL_RECYCLE`):** Non-displacing linear tail extension after DSpark's 5-draft MTP chain (`0` off [default, bit-identical to `0147`], `1` rejection-recycled 8-slot draft suffix ring buffer, `2` recycled + 4K context suffix match fallback up to 15 drafts without displacing head drafts or disabling `TF_DSV41_SPEC_DRAFT=1`; Zig-only). On Wave 14.2 (`DeepSeek-V4.1-Flash-1214`, 2x DGX Spark): `0148` default-off matches `0147` 13/13 token-id exact (`5/5` intra-equal); `TF_DSV41_TAIL_RECYCLE=2` matches 13/13 exact + `draft: false` parity and speeds up verbatim continuation `+28.0%` (`145.74 -> 186.56 tok/s`, [`results/tail-recycle-0148-wave142/`](../results/tail-recycle-0148-wave142/README.md); historical `flash17` ABBA `+34.81%` verbatim / `-3.22%` C4 wall tradeoff in [`results/tail-recycle-0096-20261208/`](../results/tail-recycle-0096-20261208/README.md)).

To get the patched engine source, for example to regenerate the settings list or build by hand:

```bash
bash docker/zig/fetch-source.sh "$(cat config/tensorfold.rev)" /absolute/new-dir /nonexistent \
  "$(cat config/tensorfold.repo)" "$PWD/patches" "$(cat config/tensorfold.patches)" "$(cat config/tensorfold.tree)"
```

### Historical `flash17` patch series (`f212eeabd`, `0001`–`0095`, tree `3dff1b16a`)

The subsections below document the earlier `flash17` patch series (`0001`–`0095` over upstream `f212eeabd`, tree
`3dff1b16a`), retained for historical provenance. Patches `0092`–`0095` from that series were ported forward into the
current `1ce28b9630` stack as `0002`–`0003`.

In that earlier `flash17` series, patches `0001`–`0072` were the DeepSeek-V4.1 engine the pair served (G, `6c4eeccda`)
not yet on upstream `main`: G's first-parent history over its upstream base `f212eeabd`, one patch per commit, each with
its author. Two of those commits were merges of a side branch holding one commit each, whose diff was exactly that
commit's; each was one patch carrying that commit's message, author and date, with a note that it came from a merge
(`0013`, Flash-Next's compute binding in its family; `0010`, engine-owned reply bytes that survive every strip). Applied
to `f212eeabd`, `0001`–`0072` gave tree `8ea3edd87`, which was the content of `6c4eeccda` except for 24 comment and
notes lines in 6 files that named internal machines, tools and people (checkout `986206947`). `0073`–`0087` followed,
then `0088`, `0089`, `0090`, `0091`, `0092`, `0093`, `0094`, and `0095` (all below); that earlier series gave tree
`3dff1b16a`, and its checkout's last commit was `6782defbf` with the fixed committer `fetch-source.sh` uses.

### Compute Lanes from the Qwen recipe (`0073`-`0087`)

The Qwen recipe (`jayleaton/qwen4-tensorfold-spark`) serves the same shared compute lane and in-model runner and
carried 14 runner and lane commits made after G's line was cut. Each of `0073`-`0086` is a cherry-pick of the commit the Qwen recipe's
patch carries, with its author and message (the gap table is in the PR):

| patches | Qwen recipe | change |
| --- | --- | --- |
| `0073`, `0074` | `0057`, `0061` | a resumed segment that ends at its EOS inside the think block a result turn reopened answers with that text; an answer left there gets the template's next turn, thinking off |
| `0075` | `0064` | a runner binding may default to the think block; with `PREFIX_SPANS=reasoning` a non-thinking chat opens no runner session (no cells, no owned value, no guide). DeepSeek's binding keeps every span by default; the flash17 profile sets `TF_DSV41_RUNNER_SPANS=reasoning` |
| `0076`-`0081` | `0070`-`0075` | the thinking budget's cut waits for a tool result's forced rows (the result lands whole, then the close), with its harness |
| `0082` | `0076` | digit stops: in reasoning, no drawn digit right after an owned inline integer; a reasoning digit run stops at 1,024 (`_DIGIT_STOP`, `_DIGIT_RUN_MAX`, on). G's line had no `lanes/round_cut.zig` (it came with Mia's call gate); the patch adds it with the loop guard, the budget and the digit stop only, in the same order |
| `0083` | `0081` | after a stop, later reasoning runs hold at 64 digits (`_DIGIT_HOLD_MAX`; the profile sets 0) |
| `0084` | `0082` | no word character glued to the inline mark (`_MARK_STOP`; the profile sets 0, and its mark is off) |
| `0085` | `0083` | the quoted rule: an inline span inside an open quotation abstains (`quoted`) (`_INLINE_QUOTED`, on) |
| `0086` | `0084` (PR #2) | the reply's runner receipt adds `"stops":{"after_value":N,"after_mark":N,"run_cap":N}` when a stop fired; other receipts are byte for byte |
| `0087` | (this recipe) | lean: `lanes/stream.zig` back within 600 lines on G's line (the budget-hold commits left it at 601), same meaning |

### DSpark staging alignment (`0088`)

With slot drafts on (`TF_DSV41_SLOT_DRAFTS=1`), each DSpark pass stages its statics (int64 then int32 arrays) in its
own pinned region, and region `g` starts at `g` times the region size. That size was `8 * len64 + 4 * len32` bytes,
which is not a multiple of 8 when `len32` is odd (a 12-slot pass at the model's block 5 and window 128: 34,020 bytes).
Every odd region therefore started misaligned. A pass covers at most 12 slots, so up to 12 live requests run one pass
in region 0. Above that the requests are split into balanced passes: with 16 slots, 13 or 14 live requests split as
`[0,7)` and `[7,..)`, the second pass stages in region 7, and both ranks panicked (`incorrect alignment` in
`dspark_dev.zig` `statics`) during the first 16 concurrent requests. `0088` pads each region to 8 bytes
(`Dev.regionBytes`, used by both callers) and adds a host test that checks every region of a 16-slot staging buffer.
With 12 or fewer live requests nothing moves; above that, a pass starting past region 0 moves by `4 * g` bytes of host
staging only, and the device copies are the same bytes. Upstream `main` has the same code (ashhart/TensorFold#3446).

### Adaptive context window (`0089`)

`0089` (Jay Leaton, an upstream candidate) adds the server's adaptive context window: each request's window is a
token budget divided by the active chats, in 256-token pages, between a floor and the static window
(`TENSORFOLD_CONTEXT_BUDGET`, `_FLOOR`, `_HOLD_S`, read by DeepSeek-V4.1 as `TF_DSV41_CONTEXT_*` too; off unless set).
A chat counts as active from its second request within the hold; requests in flight always count. The pool,
admission, NVMe session tier and the family are unchanged ([OPERATIONS](OPERATIONS.md#adaptive-context-window)).

The knobs in that historical `flash17` series were read under the boot's runner prefix (`TF_DSV41_RUNNER_*` in the
flash17 profile, `TF_RUNNER_*` for the generic names; the S3 lane runner's `TF_DSV41_COMPUTE_LANE_RUNNER_*` are listed
too). Not carried over: the Qwen recipe's `0085` media fallback (DeepSeek-V4.1 serves images natively and has its own
`TF_DSV41_IMAGES=placeholder`), its XML tool-cut fix (Qwen markup), and Mia's opt-in lane scheduling commits.

The earlier `flash17` recipe engines (`12257eb51`: upstream `0d51120a8` plus `0001`-`0207` of the earlier series, tree
`1d4482025`, and the engines before it: G `58bece1d3`, F `56200688d`, H `20ad77878`) are prefixes of that earlier
series, not of the current `1ce28b9630` stack. To roll back, check out the recipe's previous commit: its `config/` and
`patches/` pin it, and its ENGINE has the rollback table for the older engines.

### Replay prefill repeats short prompts (`0090`)

With `TF_DSV41_PREFILL=replay` (set in the flash17 profile), the decoder pass reruns layers 20 and up over the last
min(n - 1, 127) prompt rows. For a prompt of 17 tokens or fewer, that tail is at most 16 rows, and its mHC boundaries
ran in place through `mhc_cuda`'s boundary kernel. In that kernel each CTA of a column block reads all four streams
and writes one, so in place a CTA could read a stream another CTA had already rewritten. The same short request then
gave different tokens from run to run, in drafted and `draft:false` rows alike (ashhart/TensorFold#2715). BadAd84
found this and posted the cause and the one-line fix first. `0090` (Jay Leaton, co-authored with BadAd84, an upstream
candidate) writes those boundaries to the second streams buffer, as full prefill and decode already do, and adds a host
test that fails on the unpatched tree. Longer prompts (an 18-row or larger tail) emit the
same calls as before.

On upstream `main` plus only this change, with G's switch set at 4 slots, 40 sampled rows of the 10-token prompt that
parted gave one reply (it had given four), and the code prompt alone ×6 matched 6/6, `draft:false` included.

Credit, from the issue thread:
- BadAd84 found it: they posted this cause and the same one-line fix first (2026-11-14), with greedy receipts.
- nuk3s reported it and showed that only the 10-token prompt parted, never prompts of 20 to 32,768 tokens.
- OsakaTX reproduced it on a second pair. Their runs established sampled rows as the detector.
- ashhart (maintainer) narrowed it to the replay step on short prompts and asked for exactly this second-buffer fix.
`0090` is our commit of BadAd84's fix (Co-authored-by in the patch), with a sampled-row and repeat check at G's
settings.

### The thinking-only runner stops at the think close (`0091`)

With `TF_DSV41_RUNNER_SPANS=reasoning` (set in the flash17 profile), the runner opens and fires cells only while the
think block is open, with one gap: the reasoning line still open when the think block closed was ended as reasoning,
so a trace cue on that line armed a trigger that fired in the first answer token, and the engine's
`[exact, computed by the engine: ...]` line landed at the start of the answer. `0091` (Jay Leaton, an upstream
candidate) drops the armed trigger and any pending trace cell once the think block has closed, and adds a host test
that fails on the unpatched tree (the trace trigger fires) and checks that the same boundary still arms without the
setting. Inline cells were already gated; replies without the setting are unchanged.

The same change on the engine the pair serves (G, `ec876ff09` + this fix = `b8281d7b2`, 2026-11-16) was gated on the
pair before it became G. A probe of thinking chats that restate a modular power in the answer found 8 runner cells in
the answer over 6 chats without the setting and 1 over 9 with the setting alone; with this fix it found 0 of 21 over 9,
all in reasoning. Two opencode workflows then owned 63 values, 0 outside reasoning, 0 wrong.

### `sm_121` `x3gm` v3 defaults and idle RoCE CQ polling (`0092`)

On GB10 (`sm_121`), opting into `TF_DSV41_GM_V3=1` previously selected `v3_default = .{ .gu = .{ 4, 1 }, .dn = 9 }` (8-warp `MTL=2` gate/up tiles), which was slower than `v2` on `x3gm3-bench` (`57.978 ms` uniform sum vs `56.811 ms` `v2`; `21.659 ms` at 2,048 Zipf rows, `+1.2%`), whereas the 16-warp `MTL=1, KS=4` LEAN instances (`v3_variants[5]` for one rotated input and `v3_variants[3]` for two, paired with `dn = 9`) reduce 2,048-row Zipf time to `20.517 ms` (`-3.1%` vs `v2`, `-4.3%` net vs old `v3_default`, bit-identical to `v2`). On the TP=2 transport side, `Roce.proxyLoop` polled `wire.reap()` (`ibv_poll_cq`) every 64 idle iterations even when `linkIdle()` reported zero posted WQEs in flight before backing off to a 20 us sleep after `20_000_000` spins.

`0092` (Anothers, an upstream candidate) switches `v3_default` to `.{ .gu = .{ 5, 3 }, .dn = 9 }` and guards `proxyLoop`'s idle `wire.reap()` on `!r.linkIdle()` while keeping `idle_spins` at `20_000_000` (an isolated ABBA run raising `idle_spins` to `50_000_000` regressed `decode.code` by `-0.68%` and raised rank-0 idle CPU from `0.031-0.032` to `0.055-0.058` cores), with host tests in `exl3_block_exl3.zig` and atomic idle-poll tracking (`Fake.polls`, `Roce.idle_skips`) in `roce_inflight_test.zig`. On 2x GB10 TP=2 with production settings and no confounders, isolated ABBA for `!r.linkIdle()` lifted `decode.code` by `+1.24%` (`92.17 -> 93.31 tok/s`) and `multi.code.4.wall` by `+1.94%` (`147.07 -> 149.92 tok/s`), matching baseline token-for-token with `draft: true` and `draft: false`.

### 4K prefill workspace retention and AOT-aligned replay tails (`0093`)

With `TF_DSV41_PF_4K=1` and `TF_DSV41_PREFILL=replay`, multi-turn workloads on GB10 unified memory hit two avoidable stalls: prompts and remainders between `prefill_rows + 1` and `4,095` tokens ran as odd-sized single segments that missed the prebuilt 2,048- and 4,096-row AOT captures (stalling 1.5–6.5 s per unseen shape in runtime Triton JIT), and `k4Release` freed the ~2.3 GiB K4 workspace at the end of every prompt, paying `cuMemAlloc` + `memset` + `cuMemFree` latency on every >=4K request.

`0093` (Anothers, an upstream candidate, stacked on `0092`) gates `wsAgreed` on prompts that actually need K4 (`ids.len >= 4096`) or TBO pairs (`ids.len >= 2 * tbo_min`), caps sub-4,096 single segments in `replay` mode at `@min(seg, prefill_rows)` via `singleRows` (aligned with `ahead()` prefetch), and retains `k4ws.buf` in `k4Release` only when all TP ranks agree `MemAvailable >= retainFloorGiB()` (`TF_DSV41_PF_WS_RETAIN_FLOOR_GIB`, default `@max(ws + 1.0, target + 1.5)` = `6.5 GiB` at production floors `5.0 / 4.0 / 4.75 GiB`, strictly above admission and decode graph-capture floors). A low-memory eviction hook is registered with `graphs.evict_low_memory` so `graphs.room()` and `sched_host.admit()` can reclaim the idle workspace under pressure, `wsAgreedWith` always re-checks memory even while retained, and `k4ReleaseWith` preserves the TP collective invariant `(buf != null) or evicted` so unilateral rank-0 eviction never deadlocks TP=2 peers. Host tests in `review_workspace_test.zig` cover `singleRows`, `retainFloorGiB`, `k4ReleaseWith`, `wsAgreedWith` low-memory re-check, `graphs.roomWith` eviction, `in_use` gating, and asymmetric evicted-rank participation. Matched ABBA at production floors (`5.0 / 4.0 / 4.75 GiB`) lifts `prefill 3500` by `+39.76%` (`1625.0 -> 2271.1 tok/s`, TTFT `2.49 -> 1.55 s`) and `prefill 8192` by `+3.16%` (`2493.9 -> 2572.8 tok/s`); a 48-sample multi-stream + 32K soak kept rank-0 `MemAvailable` in `5.625-8.767 GiB` (rank-1 `7.045-9.947 GiB`, rank-0 `RssAnon` peak `1.912 GiB`, GPU active `101.727 GiB`, peak `104.076 GiB`) with automatic release below `6.5 GiB` and `draft: true`/`false` token-for-token parity.

### Zero-spill `sm_121` `x3ld` decode and expert epilogue fusions (`0094`)

Routed expert decode (`tf_dsv41_x3ld_v1.grouped` plus `rot_in`, `gateup_epilogue` and `down_combine`) accounts for ~49.7% of decode GPU time on 2x GB10 (`sm_121`). Previously `x3ld` held `w[NT][LW]` and `LaneMap` in registers across warp shuffles and 64-bit dynamic shifts, pushing `K2=10/12` instances to 166–168 registers with local-memory spills, `down_combine_kernel` unconditionally wrote every slot's FP32 intermediate into `s.ex.y` even when no downstream consumer read it, and `router_narrow.cuh` dropped 2-stage `x` prefetching (`XP=0`) on `RT=8` (5–8-row speculative verification windows).

`0094` (Anothers, an upstream candidate, stacked on `0093`) rewrites `x3ld` to decode staged trellis words from shared memory via 32-bit `__funnelshift_l` windows with `static_assert(LW2 <= 4)` covering all `K2=2..16` (including `K2=15` where `LW2=4`), uses `qmm_frag::grid_wait()` for PDL waits, and vectorizes the shared-memory warp reduction with `float4` (`ld_kernel<2,8,1,2,10,0>` drops from 166 to 128 registers and `dsv41_x3ld_epi_dn_1_2_10` from 167 to 126 registers on `nvcc 13.0`, 0 spills). Under `TF_DSV41_R1=1`, `block_moe.zig` selects `pd=2` on 2–16-row windows when `per_warp` is even, enables PDL (`!router_group_rot` on gate/up, always on down), fuses `mat=0,1` in `rot_in_kernel`, packs `bf16` stores through `uint2` in `store4_out`, elides `s.ex.y` when `fold` is active without `x3ld_epi`, and extends `router_narrow` `XP=2` to `RT <= 8`. All 105 affected `sm_121` kernel contract records are re-measured across `nvcc 13.0`, `13.2`, and `13.3` (`315/315` zero mismatches, `105/105` live `PASS limits` on GB10); `x3ld-epi` (`widths 2..12`) and an exhaustive `K2=2..16` check match bit-for-bit. Matched ABBA stacked on `0093` on 2x GB10 TP=2 lifts `decode.code` `+0.58%` (`89.31 -> 89.83`), `decode.mia` `+1.08%` (`50.05 -> 50.60`), `decode.prose` `+0.99%` (`47.01 -> 47.48`), `multi.code.4.live` `+2.52%` (`153.38 -> 157.24`), `multi.mia.4.wall` `+2.06%` (`107.33 -> 109.54`), and `multi.prose.4.live` `+1.55%` (`98.59 -> 100.12`), matching baseline token-for-token with `draft: true` and `draft: false`.

### In-place `dense3` routing and DSpark `r1` pass fusions (`0095`)

Even with `TF_DSV41_R1=1` and `TF_DSV41_FORMS_INPLACE=1`, three dense EXL3 projections remained on the older `strips` kernel (`tensorfold_exl3_linear_v4.linear`, 7 calls per decode window): the LM `head` (`K2=12`), prefill `L1/L14.engram.wkv` (`K2=10`), and `dspark.main_proj` (`K2=8`). Meanwhile DSpark's `r1` draft pass still launched separate Triton `_site` boundaries, unfused `q_norm`, `widen` + Triton `_rope`, unfused `wo_a -> wo_b` Hadamard rotation, and FP32 `exchange_f32` (`castBf16` + all-gather) on both attention and MoE outputs.

`0095` (Anothers, an upstream candidate, stacked on `0094`) extracts one shared `Emitter.dense3Eligible(k, n, k2)` helper and routes `block.Emitter.upstream`, prefill `engram.wkv`, and `dspark.mainProj` (chunked at `dense.rows_max` during ingest) onto `dense3` (`lanes`, converted in place over their trellis tiles at zero extra memory), and brings DSpark's `r1` pass onto non-aliasing `mhcInto(..., .boundary, false)` (keeping `x != xout` across CTAs to avoid ashhart/TensorFold#2715), `fusedNorm` (`q_norm`), `qrope=1` (`ATTN_ROPE`), `woFold` (gated on `rot_fold & 1`), and direct `.bf16` `exchange` (supported in both `dspark_gpu_device.zig` and `dspark_slots_device.zig`). Host tests in `block_test.zig` verify `x != xout` on every boundary `tf_dsv41_mhc_cuda_v1.run` in `emitPass` and `n = 200` `emitIngest` chunking. On 2x GB10 TP=2 stacked on `0094` under full CUDA graphs (`TF_DSV41_GRAPHS=1`, `TF_DSV41_DRAFT_GRAPHS=1`), matched ABBA measures `+0.18%` `decode.code` (`92.94 -> 93.11`), `+0.18%` `decode.mia` (`51.79 -> 51.89`), `+0.16%` `decode.prose` (`47.60 -> 47.67`), and `+1.01%` `multi.prose.4.wall` (`96.95 -> 97.92`) with zero extra GPU memory (`101.59 -> 101.58 GiB`), `13/13` `bench/speed.py --suite exact` token-ids equal, and `6/6` `short10` repeats bit-identical for both drafted and `draft: false`.

### Historical `flash17` engine (`f212eeabd`) against earlier pins

`6c4eeccda` sits on upstream `f212eeabd` (2026-11-09), 2,517 commits newer than the previous pin `0d51120a8`.
Among the upstream changes: tool-call ids keyed over the request (a replay names its calls again;
`TENSORFOLD_TOOL_ID_KEY_FILE`), opt-in chunked prefill admission for long prompts (`TENSORFOLD_PREFILL_POLICY`,
`_ORDER`, `_TOKENS`), `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS`, and Engram shards whose direct reads refuse a sector read
buffered instead of failing. Flash17's `dsq-1` checkpoint admission is on upstream itself at this base (`b284ce1e2`,
the upstream form of the previous series' `98f2a3896`). The G line adds:

- the compute lane and the in-thinking runner in TensorFold's shared core, each family binding its own names: the
  generic `TF_COMPUTE_LANE*` / `TF_RUNNER*`, or DeepSeek-V4.1's `TF_DSV41_COMPUTE_LANE*` / `TF_DSV41_RUNNER*` as
  before (a boot sets one or the other; both is a startup error). The flash17 profile keeps the `TF_DSV41_*` names;
- engine-owned reply bytes (the runner's written values) that survive every prose strip, cut at each format's own call
  openers;
- `TF_DSV41_ENGRAM_READERS` and `TF_DSV41_PROMPT_PROF`;
- the image's CUDA 13.3 forward-compatibility layer (below).

The image does not ship PDFium, so PDF inputs (`--vision-pdf`, upstream) stay unavailable, as on G's own image; the
image's library check lists `libpdfium.so` with the HIP runtimes as not requested.

Both engines have IDX_SPLIT, IDX_IOTA, ROT_FOLD, KV_MIRROR, DEPTH_OVERHEAD_MS, `TF_DSV41_SESSION_LCP_RESUME` (#80),
the NVMe session-restore fix (#86), `deadline_s`, `compute_executed`, `TF_DSV41_COMPUTE_LANE_DEFAULT`, the runner's
COMMIT / ABSTAINS / INLINE_CHAIN / INLINE_MARK, and undeclared tool calls returned whole. Only the previous engine has
`TF_DSV41_RUNNER_SPEC_HOLD` (speculation that survives a runner fire, off in the profile); the launcher refuses
nothing for it but warns that this engine does not read it.

### CUDA forward compatibility

G serves on NVIDIA's CUDA 13.3 user-mode driver (libcuda 610.43.02) over the Sparks' older kernel module.
[`scripts/build-compat-image.sh`](../scripts/build-compat-image.sh) layers it over the runner image: it copies the
driver files out of NVIDIA's NGC PyTorch 26.07 container (by digest, the base of Mia / MiaAI-Lab's dual-Spark image;
`COMPAT_IMAGE` / `COMPAT_PATH` take another image holding the same files), requires exactly the files and links in
[`docker/compat/compat.sha256`](../docker/compat/compat.sha256) and
[`compat.links`](../docker/compat/compat.links), and sets the entrypoint
[`tf-compat-entry`](../docker/compat/tf-compat-entry). The entry puts the driver first on the loader path only while
the host kernel module is older than 610 and `cuInit` succeeds through it, and logs one line saying which driver runs;
`TF_CUDA_COMPAT=0` in the profile forces the host driver (`run-zig.sh` accepts 0 or 1 and passes it to the
entrypoint; the engine does not read it). The engine files and labels are the runner image's.

[`config/tensorfold-settings.txt`](../config/tensorfold-settings.txt) lists every `TF_*` / `TENSORFOLD_*` setting
the pinned engine reads. The launcher forwards exactly the ones a profile sets, plus `NCCL_*`, never credential
names. It refuses a renamed or removed setting (for example `GLM53_TF_ROCE_FAST`, now `TF_TP_ROCE_FAST`) and warns
about any other engine-looking name the pin does not read, so an old profile cannot silently fall back to defaults.
Every pin bump regenerates the list from the new engine source, and a test fails when the two disagree:

```bash
python3 scripts/engine_settings.py generate /absolute/new-dir   # the patched checkout above, after any pin or series change
```

`tensorfold-dsv41 serve` owns rank 0; `tf-dsv41 follow` owns rank 1. `dsv41-serve` is the upstream build target,
not the executable name. The experimental family requires `TF_EXPERIMENTAL=deepseek`.

The previous recipe engine was patches `0001`-`0207` of the earlier series (`12257eb51`): `1ea71240a` plus two
server commits (see
[Undeclared tool calls](#undeclared-tool-calls-at-this-pin)). `1ea71240a` (`0205`) is `7b79ef92d`
plus two commits for [#80](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/80) (see
[Rewritten histories](#rewritten-histories-at-this-pin)).
`7b79ef92d` (`0203`) is `07106059c`, the exact engine source of the compute-lane
studies ([compute lane](compute-lane.md)), plus seven commits. `07106059c`'s tree is byte-identical to the measured
source `3a429d6f1` (tree `c3636e6da`), with the same history re-recorded under one author. It is G plus `deadline_s`,
the engine-held compute lane with its sandbox, and the experimental in-model runner, which stays off unless its settings
are set. The first added commit (`e5172c4a2`) is `TF_DSV41_COMPUTE_LANE_DEFAULT` (unset: no change), which gives every
thinking chat the runner's guide and, when its reply has room for a call, the built-in tool, and reports
`compute_executed`; the flash17 profile turns it on with the runner
([compute lane](compute-lane.md#compute-in-every-chat)). The second (`75d774470`) changes only what that setting
does: a client's own `python` function keeps the name for its request (the built-in tool steps aside), and
`compute_executed.calls` counts only calls that ran. The third and fourth (`012767b62`, `8a6ce56a3`) offer the built-in
tool only to a thinking chat whose reply has room for a call (`max_tokens` at least 1024, no stop strings, logprobs or
structured output; the guide stays on every thinking chat), and never return a built-in call the engine could not run
([compute lane](compute-lane.md#when-the-built-in-tool-is-offered)). The fifth (`01a62132c`) makes the runner's
inline cells abstain after a TeX or worded operator (`\(4 \times 49 - 11 =` had got the value of `49 - 11`). The sixth
and seventh (`5f3e98939`, `7b79ef92d`) are upstream #2182 by Sergey Tretyak (goshi), cherry-picked unchanged from
`f1402df75` and `6cb6ca1c9`: `Disk.validate` now agrees with the stash contract and the replay drafter, so a session
parked on the NVMe tier under `TF_DSV41_PREFILL=replay` is restored instead of failing with `BadBlob` and prefilling
again ([#86](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/86), reported by crystal8194; the
measurement is under [Session restore at this pin](#session-restore-at-this-pin)). [compute
lane](compute-lane.md) lists the measured G commits'
counterparts in this history.

The recipe pinned `01a62132c` (`0201`, without #2182) before; earlier it pinned release candidate G, `58bece1d3` (patch
`0050` gives its tree, apart from the comment lines above). G is candidate F (`56200688d`, the
fallback pin) plus the compute lane (`TF_DSV41_COMPUTE_LANE`, off in the engine, on in the flash17 profile; [OPERATIONS](OPERATIONS.md)) and its
executor. F carries the opt-in settings the flash17 profile turns on (the KV mirror, both rotation folds, the indexer
row split, Engram shard validation and five others; [FLASH-1017](FLASH-1017.md)). Both descend from stable head H
(`20ad77878`, the previous pin), which has flash17 `dsq-1` checkpoint admission from `98f2a3896` and boots the real
flash17 pack on TP2. H added:
- DeepSeek-V4.x chat rendering, sampling defaults and tool-schema holding;
- the Spark stats keys in replies (on by default for DeepSeek; `TENSORFOLD_WIRE=native` turns them off);
- since `314c7a911`: the explicit non-strict tool fallback, pool-growth agreement only on page growth, DSpark statics
  without a context drain, KV transactions that back up only the ratio-2 carries, and grammar masks staged and sent
  only for constrained rows. `TF_DSV41_GRAMMAR` is honoured again: unset, empty or `1` (the default) serves
  structured output, `0` refuses it, and any other value stops the boot.

A local checkout or a bundle remains the
fallback, as described below. This source support is not a new
pack/device qualification. Do not edit a pack config to bypass admission checks. Native images, structured output,
defaults, sessions and sampling still require migration qualification; historical production results do not
qualify this pin.

> The sections from here on measured the previous recipe engines: "this pin" in them means the engine each one
> names (`7b79ef92d`, `1ea71240a`, `12257eb51`, H), not `6c4eeccda`.

## Session restore at this pin

[#86](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/86): with the replay prefill and no
`TF_DSV41_SESSION_DELTA`, every session restore off the NVMe tier failed `Disk.validate` with `BadBlob`, so a
returning long conversation paid its whole prefill again. Upstream #2182 (goshi) relaxes the two checks that no writer
honours; crystal8194 measured it on G (`58bece1d3` plus #2182) at 16 `resumed ... from NVMe`, 0 `BadBlob` and a warm
4x60k TTFT of 0.4 s instead of 30.6 s.

On this pin, one TP2 boot of the flash17 default profile (`r-7b79ef92d846-runner`, 2026-11-08), `vllm bench serve`
prefix_repetition, 4 prefixes x 60,000 tokens + 512 suffix, 16 prompts, `--max-concurrency 1`, `--seed 0`, 256 output
tokens, `--ignore-eos`, cold then the same 16 prompts warm (TTFT from the engine's `done` lines, all 16 requests):

| | issue, G (`58bece1d3`) | this pin, cold | this pin, warm |
| --- | --- | --- | --- |
| TTFT median | 30.6 s cold, 30.6 s warm | 25.24 s | **0.300 s** (0.289-0.314) |
| `BadBlob`, both ranks | 16 | 0 | **0** |
| `resumed ... from NVMe` / `from RAM` (rank 0) | 0 / 0 | 0 / 0 | 0 / **16** (60,496 of 60,512 tokens each) |

The issue's G figures come from crystal8194's profile, not this one. The warm cell resumed from the RAM tier. vLLM's client marked 2 of the 16 cold requests failed ("never received a
valid chunk") although the engine logged all 16 complete (256 tokens, HTTP 200); its own cold median over the other 14
is 28.73 s.

To force the NVMe tier, the same profile with only `TF_DSV41_SESSION_RAM_MIB=16` added (no 60k entry fits in RAM;
goshi's recipe on #86) was booted on the previous pin and on this one, the same day: 6 distinct prompts of 60,000 +
512 tokens cold, then the same 6 warm, otherwise as above (engine TTFT, all 6 requests of each cell):

| `SESSION_RAM_MIB=16` | `01a62132c` (previous pin) | `7b79ef92d` (this pin) |
| --- | --- | --- |
| cold TTFT median | 24.84 s | 25.61 s |
| warm TTFT median | 25.23 s (prefilled from 0) | **0.353 s** (0.300-0.371) |
| `BadBlob`, rank 0 / rank 1 | 6 / 6 | **0 / 0** |
| warm `resumed ... from NVMe` / `from RAM` (rank 0) | 0 / 0 | **5** / 1 |
| entries that "did not come back" (rank 0) | 6 | 0 |

The previous pin reproduces #86 on this pair; this pin restores five of the six from NVMe (60,496 of 60,512 tokens
each) and the sixth from RAM. Rank 1 logs `BadBlob` but not resumes, so resumes are counted on rank 0. The upstream
host tests add 13 `session_codec` cases (`zig build test-dsv41-device-host` 240/240 here against 227/227 before).
vLLM's client marked 2, 4 and 1 requests failed in the old pin's cold and warm cells and the new pin's cold cell; the
engine logged every request complete.

## Results at this pin (2026-10-29/30)

These are measured on one pair of Sparks against reference A, the engine export of public recipe `60b6688`. They are
paired spot checks, not a full qualification.

- **A/C correctness** (phase 2, C = engine `314c7a911`, two quiet ABBA pairs):
  - 97/97 gates in every selected job.
  - The cross-arm token differences were only in forced `tool_choice` cells. For named, C renders only the named
    tool. For required, the prompt is the same; the token path differs and the calls are the same.
- **H on TP2** (the benchmark harness's real-pack boot):
  - ready, smoke "391", canary pass, strict tools pass;
  - 2048-token greedy decode in 52.5 s;
  - no missing Triton variant on either rank.
- **H spot ABBA vs A** (two pairs, all four jobs CPU-quiet): 18/18 gates in every job, and 77 token comparisons per
  pair, 0 different.
- **This recipe's launcher at H on TP2** (`scripts/serve.sh`, the flash17 profile, image built from a bundle with
  key-file authentication):
  - both effective profiles carry `TF_TP_ROCE_FAST=1`, `TF_TP_MAILBOX_MAX_KB=1024`, `TF_TP_PLAN_LINK=rdma` and
    `TF_DSV41_GRAMMAR=1`, and the running engines' environments have the same values;
  - `--check-aot` passes on both ranks, and preflight passes;
  - each rank logs `roce fast on`, a 1024 KiB mailbox region (`len 4202496`) and its plan link pinned to a CPU;
  - ready in 335 s (319 s on a second boot);
  - 401 without the key, smoke "391", and one strict required tool call with schema-valid arguments;
  - a clean `serve.sh stop`, and the key appears in none of the receipts.

| arm/A (higher is better) | C at `314c7a911` | H, pair 1 | H, pair 2 | H, median |
| --- | ---: | ---: | ---: | ---: |
| prefill 8K tok/s | 0.864 | 1.057 | 1.069 | **1.063** |
| native decode, code T0, 1 stream | 0.975 | 0.992 | 1.017 | **1.004** |
| native decode, code T0, 2 streams | 0.959 | 0.991 | 0.990 | **0.991** |
| native decode, code T0, 4 streams | 0.958 | 0.968 | 0.977 | **0.973** |
| tools auto, 1 stream, per stream | 0.881 | 1.058 | 0.987 | **1.022** |

Still open at H: 4-stream decode is 2.7% behind A. Auto-tool calls still pay for a synchronous grammar fill on rank 0
and whole-mask messages to the peer, which needs a lane-core redesign.

## Build and checks

[`scripts/build-native.sh`](../scripts/build-native.sh) supplies the pin to [`docker/zig/Dockerfile`](../docker/zig/Dockerfile).
The builder uses Zig 0.17.0, CUDA 13 and real sm_121 images; the runtime keeps NCCL, verbs/mlx5 and pinned cuBLAS
library verification. A host compile with empty or synthetic GPU images is insufficient for serving.
The image also builds the three libraries the engine loads from `lib/` beside `bin/` (upstream
`packaging/RUNTIME.md`). Each is from a pinned source, and each is checked for the engine's entry points and its version:
- `libtfgrammar.so` (`zig build grammar` over xgrammar v0.2.8 at its tag commit) for structured output and required
  or named tool calls; without it those requests get HTTP 400;
- libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 decoders (by tarball sha256) for JPEG and WebP image input.

The image's library proof refuses any other library name the binaries can open, except HIP RCCL and FFmpeg video,
which this image does not request.

`scripts/build-native.sh -t tensorfold-dsv41:local` fetches the upstream pin from that repository and applies the
series. To build without the network, or from your own copy, supply an upstream checkout containing the pin (the
series is applied the same way):

```bash
TENSORFOLD_SOURCE=/absolute/TensorFold scripts/build-native.sh -t tensorfold-dsv41:local
```

The script reads the exact revision from the pin file, fetches only that revision's
history into temporary scratch, and creates a self-contained bundle. It does not
modify the supplied checkout, use its working-tree edits, or require its HEAD to
match the pin. For transfer to another builder, such as a Spark that has no engine checkout, create a bundle
containing upstream `main` and supply the bundle file instead:

```bash
git -C /absolute/TensorFold bundle create /absolute/tensorfold.bundle main
git -C /absolute/TensorFold bundle verify /absolute/tensorfold.bundle   # must list the pin's history
TENSORFOLD_SOURCE=/absolute/tensorfold.bundle scripts/build-native.sh -t tensorfold-dsv41:local
```

The bundle must contain the pinned commit and all of its history (`git bundle create ... <branch>`, not a range).

Bundle prerequisites and exact commit resolution are verified locally and again in
the Docker builder. A supplied invalid/incomplete bundle fails without falling back
to the network. Only the Dockerfile, source resolver, shared credential boundary and selected bundle enter the
temporary build context; it is removed when the command exits. The bundle never
enters the runtime image. Without `TENSORFOLD_SOURCE`, the builder fetches the same
pin, by commit, from `config/tensorfold.repo`; it does not follow a moving branch. Only the patches the series
names enter the build context, and a missing or duplicated number stops the build.

Follow the pinned upstream `AGENTS.md`, `CONTRIBUTING.md`, `.zig-version` and native contributor documentation for
engine changes. Upstream gates include fmt, lean with zero new finding identities, host/golden/security/fuzz/kernel
contracts and relevant device/model checks. This repository's retained tests exercise recipe tooling:

```bash
python3 -m pytest -q tests
bash scripts/check-public.sh --history
gitleaks git --redact
gitleaks dir --redact
```

Run compute in the authorized isolated environment. Those checks do not establish a checkpoint/device receipt.

## Assets and historical provenance

Native serving needs `rope.bin`, `engram-token-map.bin`, a complete `aot/` and local rank Engram weight shards.
The older export and all its kernel/reference generators remain under `engine/` pending a separate equivalence audit.
Python build-only asset generators remain necessary for RoPE and Triton kernels; they do not run inference or ship
in the serving image. Their retained dependencies and limitations are described in [ZIG-SERVE](ZIG-SERVE.md).

The earlier public recipe and measurements remain reproducible at
[60b6688](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/tree/60b66888a1a379fb38bf85c232b27ec60b007373).
No old result is relabelled as a measurement of this pin. TensorFold's source, model files and generated kernels keep
their copyright and license notices.

For the host-tooling regression gates, use Ruff **0.17.3** and set `RUFF` to its
executable if it is not on `PATH`. Set `BASH32` to a real GNU Bash 3.2 executable
for the publication portability tests; those tests verify the reported shell
version and execute clean, finding and empty-list cases. The all-ok preflight test
injects measured latencies; real disk latency remains an operator measurement,
with the production 300 µs warning threshold unchanged.

The core lint command reads `.ruff.toml`, which excludes only the frozen,
hash-pinned study records in `bench/compute-lane/`. Do not add `--isolated` to that
command: it would ignore the archive policy. The archive's import, link, manifest
and oracle checks remain separate gates; the exclusion does not qualify them.

```bash
ruff check --select E4,E7,E9,F .
ruff format --isolated --check bench/speed.py scripts/preflight.py tests/bench/test_speed.py tests/scripts/test_preflight.py
```

Compare core-lint findings by identity against the base; a smaller total does not
compensate for newly introduced findings. Run the tooling and full retained suites
in the authorized compute environment. Keep the original 16 inherited compiler
errors explicit until their historical source/toolchain prerequisites are addressed.

The subprocess architecture regression gate parses launcher Bash syntax with
`tree-sitter==0.25.2` and `tree-sitter-bash==0.25.1`. Install these alongside pytest
in the isolated check environment. It rejects direct external commands and exec
in the host watchdog/launchers, including nested substitutions; `safe_shell.sh`
is the single adapter to the checked `safe_exec.py` supervisor. The build stage
includes Python only for that boundary; the serving runtime remains native.

The syntax/AST gate guards against accidental bypasses in the repository's own
code. It is not a sandbox against deliberately obfuscated code or trusted operator
configuration. Executable payloads must be statically auditable; unresolvable
dispatch is rejected outside the explicitly reviewed adapter.

All host tooling shell quoting goes through `scripts/safe_quote.py`. It checks raw
values with the shared credential rule before encoding shell syntax, including
nested SSH commands and the worker supervisor path. The checked spawn boundary
remains in place. The source gate rejects direct quoting outside this adapter.

Diagnostic subprocesses use `safe_exec.child_environment`: credential names and
credential-bearing aliases are absent, and tainted operational controls are
refused rather than dropped into defaults. Shell configuration keeps known values
unexported; validators receive them through private descriptors confined to exact reviewed
supervisor entries. These descriptors are consumed and closed before diagnostic
children start. Typed process ownership and deadline metadata remain supervisor
controls, independent of credential-bearing settings. Credentials are never carried in a registry
environment variable or executable argv. Serving authentication uses the native
read-only key-file transport described in OPERATIONS.

Literal/known-variant masking remains an output backstop, never the boundary.
Output is strictly line-based and stateless: each complete physical line is masked
in place and released immediately. Nothing is decoded, buffered, reconstructed or
withheld; credential isolation, rather than output framing, protects environment
dumps of every encoding. Ordinary settings, metrics and following errors remain
readable. Complete JSON documents are masked field by field. See SECURITY.md.
Docker state evidence uses a typed State allowlist and never captures Config.Env.
The reference SSH loader also uses the checked argv/quoting supervisor; binary
model bytes remain a data transport, and failed/unparseable responses are not
saved as metadata or diagnostics. The copied historical TP transport harness is
an unavailable stub; use the pinned upstream checkout for qualified transport work.
The quoting gate discovers executable code across the entire recipe, including
reference CLIs. Synthetic test quoting has exact, reviewed call-site exceptions.

Checked children also drop shell startup hooks (`BASH_ENV`, `ENV`,
`PROMPT_COMMAND`, exported Bash functions, `SHELLOPTS`, `BASHOPTS` and `PS4`).
Controlled Bash children disable profile and rc loading. Explicit operator CONFIG
loading remains trusted, quiet and separate from implicit shell startup. Remote
diagnostics run through the worker's checked supervisor under `env -i` with a
fixed system PATH; SSH configured RemoteCommand is disabled for these commands.
The worker checkout must contain the same shared boundary scripts. Serving keys
remain in the separately mounted key file, never in remote session
environment or diagnostic arguments.

## Rewritten histories at this pin

A session resumes only from a stored entry that is an exact prefix of the new prompt, so a client that rewrites the
middle of a history (drops an old image, edits a message, compacts) prefills from the last entry before the change:
on a long agent session often the whole context ([#80](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/80)).
A longer entry cannot be cut at the change: every layer's sliding-window ring, the ratio-2 carries and the replay stash
at that token depend on the history, and only a snapshot taken there holds them.

`a3cf60d67` and `1ea71240a` add, all off unless `TF_DSV41_SESSION_LCP_RESUME=1`:

- **Checkpoints.** The prefill planner also snapshots a prompt at every multiple of `TF_DSV41_SESSION_LCP_EVERY`
  tokens (default 32768, a multiple of 16), before its replay point; the first is the first multiple at or past the
  64-token snapshot minimum (`1ea71240a`: a spacing of 16, 32 or 48 made none before). A rewritten history resumes
  from the last checkpoint before the change. Each one is an ordinary RAM-tier entry (a few MB of bounded state, no
  extra pool pages).
- **Prerequisite.** Only the round planner (`TF_DSV41_PREFILL_PIECES=1`, which needs `TF_DSV41_OWN_PREFILL=1` and
  `TF_DSV41_PROMPT_TAIL=verify`, both defaults) saves checkpoints. Whole-prompt mode (`TF_DSV41_PREFILL_PIECES` off)
  snapshots each prompt once, so there the setting makes no checkpoints. The shipped profiles use the planner.
- **Retention.** Checkpoints take their conversation's recency on every resume, so the RAM budget evicts a chat's older
  turns before them; an evicted checkpoint is dropped, never written to the NVMe tier.
- **Images.** A resume never starts inside an image's positions; it moves back to an entry at or before the image.

With the setting unset the planner's pieces, the snapshots and every resumed row are those of `7b79ef92d` (a host test
compares a trace of both). Whatever the setting, an admission that loses at least 1,024 tokens of reuse logs
`sessions: slot S: a N-token prompt diverged at token D (stored M); it prefills from P`.
[IMAGES](IMAGES.md#long-histories-with-many-images) explains why a history with many images is rewritten.

Measured on two Sparks with the same commit ported to the serving engine `5d25d4ff4` (2026-11-11, G's recipe, knob on;
nine turns, a 67.5K-token log then eight screenshots; the ninth turn drops the oldest screenshot): the rewritten
68,632-token turn resumed 65,536 tokens from RAM and reached its first token in 1.97 s, against 43.99 s for a cold
prefill of the same prompt with the knob off, and its greedy reply equals the cold one token for token.

## Undeclared tool calls at this pin

A model sometimes calls a tool by a name the request did not declare: an agent client such as OpenCode 2 declares
its shell tool as `shell`, and DeepSeek-V4.1 can write a call to `bash` after a history of such calls. Up to
`1ea71240a` the server kept that well-formed call as the reply's text, so the reply ended with `finish_reason: "stop"`
and no `tool_calls`, and the client took the DSML block as its final answer and ended the turn. An outside OpenCode
2.2.7 benchmark of this recipe at `176024b` lost 4 of its 30 trials this way, by the reporter's reading of the
transcripts; [the report, its 30 rows and what each source shows](../results/undeclared-tool-20261112/README.md). By
that report, vLLM returns the call, the client answers that the tool is unknown, and the model retries; we have not
measured that recovery.

`3ca06dd4b` returns it the same way, and `12257eb51` requires the call to be whole: a whole call block naming an undeclared tool is a `tool_calls` entry with
`finish_reason: "tool_calls"`, streamed or not, when the name is 1 to 64 letters, digits, `_` or `-` and the arguments
are a JSON object. Everything else stays as before: a declared tool keeps its declared spelling; a name with spaces,
dots or other characters, malformed or unclosed blocks (an undeclared XML or GLM call with stray text in its markup
too, in either call mode), and bare JSON that names no declared tool (a structured answer) stay text; a request without tools never gets a tool call; a call inside the reasoning is never made; and a
call cut by the end token or `max_tokens` is completed only for a declared tool. The engine's upstream line kept
undeclared calls as text to match its frozen Python answers (`7be90a36b`), although its API docs describe this
behaviour, so the change is a recipe patch (`0206`, `0207`) with its own host tests: they fail on `1ea71240a`, and one replays
DeepSeek-V4.1's own reply captured on the Sparks (a request declaring only `shell`, after two `bash` calls in the
history, answered with a DSML `bash` call and `finish_reason: "stop"`).

# Changes since G13

The production engine went `767ad9f` (G13) -> `356a188` (G14) -> `7954c1d` (G15a) -> `da5ae43` (G16) -> `cd4245a`
(G18) -> **`7bd2d67`** (G19). Each window's write-up is in [`docs/campaign/`](campaign/README.md).

## Engine: the engine G serves (pin `6c4eeccda`)

- **Opt-in non-displacing linear tail extension after DSpark MTP** (`patches/0096`). `TF_DSV41_TAIL_RECYCLE` (default `0` off; `1` rejected-suffix tail, `2` rejected-suffix + context-suffix tail, paired with `TF_DSV41_DRAFT_DEPTH=15`) appends matched continuation tokens after DSpark's 5-draft chain inside the same single linear verification pass, keeping `TF_DSV41_NO_COPIES=1` and `TF_DSV41_SPEC_DRAFT=1` active. Verified with `185/185` `zig build test-dsv41-draft`, `13/13` `bench/speed.py --suite exact` token-id parity, `draft: false` parity, and `+34.81%` in matched ABBA on deterministic verbatim code editing (`118.34 -> 159.53 tok/s`, `57 -> 31–32` warm rounds; opt-in tradeoff of `-1.5%` to `-3.9%` on non-verbatim C4 wall throughput documented in ENGINE, receipts in `results/tail-recycle-0096-20261208/`). See [ENGINE](ENGINE.md#non-displacing-linear-tail-extension-after-dspark-mtp-0096).
- **Full `dense3` (`lanes`) routing and `r1` DSpark pass fusions** (`patches/0095`). Under `TF_DSV41_R1=1`, `head` (`K2=12`), prefill `engram.wkv` (`K2=10`), and `dspark.main_proj` (`K2=8`) share `Emitter.dense3Eligible` and run on `dense3` (`0` remaining `linear_v4` calls, zero extra GPU memory under `TF_DSV41_FORMS_INPLACE=1`), and DSpark folds non-aliasing `mhcInto(..., .boundary, false)`, `fusedNorm` `q_norm`, `qrope=1`, `woFold` (gated on `rot_fold & 1`), and direct `.bf16` TP exchanges (13/13 `bench/speed.py --suite exact` equal, 6/6 `short10` repeatable drafted and `draft: false`). See [ENGINE](ENGINE.md#in-place-dense3-routing-and-dspark-r1-pass-fusions-0095).
- **Zero-spill `sm_121` `x3ld` expert decode, fused `rot_in`, and `RT=8` router prefetch** (`patches/0094`). `x3ld` decodes staged trellis words from shared memory via 32-bit `__funnelshift_l` (`LW2 <= 4` for `K2=2..16`, `qmm_frag::grid_wait()`, `float4` shared reduction), `block_moe` selects `pd=2` on 2-16 row windows when `per_warp` is even, `exl3_experts` fuses `rot_in` `mat=0,1` and skips unused `s.ex.y` writes with `uint2`-packed `bf16` stores, `router_narrow` extends `XP=2` to `RT <= 8`, and all 105 `sm_121` contract records are re-measured across `nvcc 13.0`, `13.2`, and `13.3`. See [ENGINE](ENGINE.md#zero-spill-sm_121-x3ld-decode-and-expert-epilogue-fusions-0094).
- **4K prefill workspace retention above retain floor with low-memory eviction and AOT-aligned replay tails** (`patches/0093`). Under `TF_DSV41_PF_4K=1` and `TF_DSV41_PREFILL=replay`, sub-4K prompts skip K4 agreement, sub-4,096 single segments cap at `min(seg, prefill_rows)` (matching `ahead()` prefetch), and `k4Release` retains the ~2.3 GiB workspace only above `TF_DSV41_PF_WS_RETAIN_FLOOR_GIB` (default `6.5 GiB` at prod floors, above admission and graph-capture floors), with a low-memory eviction hook called by `graphs.room` and `sched_host.admit` and a symmetric TP collective invariant. See [ENGINE](ENGINE.md#4k-prefill-workspace-retention-and-aot-aligned-replay-tails-0093).
- **Tuned `sm_121` `x3gm` v3 defaults and quiet idle RoCE CQ polling** (`patches/0092`). `v3_default` now selects the 16-warp `KS=4` LEAN gate/up instances (`.{ .gu = .{ 5, 3 }, .dn = 9 }`) for `TF_DSV41_GM_V3=1` on GB10 (bit-identical to `v2`), while `Roce.proxyLoop` skips `ibv_poll_cq` when `linkIdle()` holds (keeping `idle_spins` at `20_000_000` and the idle sleep at 20 us). See [ENGINE](ENGINE.md#sm_121-x3gm-v3-defaults-and-idle-roce-cq-polling-0092).
- **The thinking-only runner no longer writes into the answer** (`patches/0091`). With
  `TF_DSV41_RUNNER_SPANS=reasoning`, a stated computation cued on the last line of thinking could fire as the think
  block closed and put the engine's `[exact: ...]` line at the start of the answer. Armed and pending trace cells are
  now dropped at the think close. See [ENGINE](ENGINE.md#the-thinking-only-runner-stops-at-the-think-close-0091).
- **Identical short prompts repeat exactly under replay prefill** (`patches/0090`). With `TF_DSV41_PREFILL=replay`, a
  prompt of 17 tokens or fewer could give different tokens on the same request, because its replay ran the mHC
  boundaries in place and the kernel's blocks raced. They now write the second streams buffer. Longer prompts are
  unchanged. See [ENGINE](ENGINE.md#replay-prefill-repeats-short-prompts-0090).
- **Sixteen slots no longer panic at the 13th live request** (`patches/0088`). With slot drafts, a DSpark pass covers
  at most 12 slots, and 13 or 14 live requests split into passes whose second staging region (region 7) started at a
  misaligned address, so both ranks stopped with `incorrect alignment`. Regions are now padded to 8 bytes. Four and eight slots are unchanged. See
  [ENGINE](ENGINE.md#dspark-staging-alignment-0088).
- **Compute Lanes caught up with the Qwen recipe** (`patches/0073`-`0087`). In reasoning the runner now stops a
  model-written number from running on: no digit right after an owned inline value, and a 1,024-digit cap per run; the
  stopped token becomes a newline and the reply's `tensorfold.runner` receipt lists it under `"stops"`. An inline
  expression inside an open quotation is no longer owned. With `TF_DSV41_RUNNER_SPANS=reasoning` (set in the flash17
  profile) a non-thinking chat gets no runner session, so its bytes are the runner-off server's. A thinking budget no
  longer cuts inside a held tool result, and an answer left inside a think block a result reopened is returned as the
  answer. See [ENGINE](ENGINE.md#compute-lanes-from-the-qwen-recipe-0073-0087).
- **The recipe builds the engine the pair serves.** Upstream `f212eeabd` plus `patches/0001`-`0072` give `6c4eeccda`'s
  content (24 comment lines reworded), 2,517 upstream commits newer than the previous pin. The compute lane and runner
  now live in TensorFold's shared core; the profile's `TF_DSV41_*` names still work. `TF_DSV41_RUNNER_SPEC_HOLD` is
  gone. The image gains the CUDA 13.3 forward-compatibility layer G serves on (`scripts/build-compat-image.sh`), and
  the flash17 profile sets G's RoCE poller / stagger values and its draft acceptance log. See
  [ENGINE](ENGINE.md#this-engine-against-the-previous-recipe-engine).
- **The settings list missed names the engine composes through a family binding.** `scripts/engine_settings.py
  generate` now follows a binding's prefix and alias names, bindings derived from them and knob groups that hand their
  prefix on, so `TF_DSV41_RUNNER_CPUS` / `_NICE` and the `TF_DSV41_COMPUTE_LANE_RUNNER_*` names are listed (at the
  previous pin it already listed all but the `CPUS` / `NICE` four).

## Bugs fixed

- **A tool call to an undeclared name ended an agent's turn** (pin `12257eb51`). When the model called a tool the
  request did not declare (OpenCode 2 declares `shell`; DeepSeek-V4.1 sometimes calls `bash`), the server returned
  the well-formed DSML call as text with `finish_reason: "stop"`, and the client ended the turn. An outside OpenCode
  2.2.7 benchmark traced its 4 failed trials out of 30 to this
  ([report and rows](../results/undeclared-tool-20261112/README.md)). The call now comes back as a `tool_calls`
  entry, as on vLLM, so the client can answer that the tool is unknown. Names with spaces or dots, malformed blocks
  (stray text in an undeclared XML or GLM call included) and requests without tools stay as before
  ([ENGINE](ENGINE.md#undeclared-tool-calls-at-this-pin)).
- **A history rewritten mid-way prefilled the whole context, silently** (pin `1ea71240a`,
  [#80](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/80)). Dropping an old image past
  `TF_DSV41_VISION_MAX_IMAGES` changed the prompt at that image, so no stored entry prefixed it: 216–278 s at ~500K
  tokens, with no log line. Each such miss is now logged with where the prompt diverged; `TF_DSV41_SESSION_LCP_RESUME=1`
  (off by default; needs the round planner, `TF_DSV41_PREFILL_PIECES=1`, as the shipped profiles) adds prompt
  checkpoints so the rewritten turn resumes from the last one before the change
  ([ENGINE](ENGINE.md#rewritten-histories-at-this-pin)). [IMAGES](IMAGES.md#long-histories-with-many-images) explains
  why many images rewrite a history: a request's images share one 1,024-position budget. Reported with a full analysis
  by Capicua25x.

- **NVMe session restores failed with `BadBlob`** (pin `7b79ef92d`, [#86](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/issues/86)).
  `Disk.validate` required a stash span of at most the ring and no drafter offset without drafter rings; neither holds
  under `TF_DSV41_PREFILL=replay`, so every restore off the NVMe tier re-prefilled. Upstream #2182 by goshi, reported
  and confirmed by crystal8194; [ENGINE](ENGINE.md#session-restore-at-this-pin) has the measurement.
- **A duplicate image in one request killed both ranks** (G16). The vision row store counted a reference per
  occurrence of an image, so an agent history that resends the same screenshot released it early; the next request
  with that image raised `KeyError` inside rank 0's prefill forward, rank 1 waited in the exchange, and both ranks
  died. The store now counts each image once per request table. Two tests that fail on the old code.
- **The serving memory leak was the CUDA graph cache** (G16). The verify-graph key carries the context bucket (then
  2,048 tokens), so agent sessions growing to 120K tokens kept capturing new graphs (132 held in one soak, ~15 MiB of
  driver host memory each), until MemAvailable sat at the capture floor. Now an LRU cache capped at 48
  (`TF_DSV41_GRAPHS_MAX`) with context buckets 1.25x apart past 32K (26 buckets to 300K instead of 147; replay ==
  eager as before). Host trims also moved off the round thread (they were not the leak).
- **Graph-eviction cascade** (G17-G19). Under the capture floor the cache evicted a quarter of its graphs at every
  refused capture, so the long-prefill dips of one soak walked the cap from 48 to 8. Now one eviction a memory dip (then the freed pool
  is released and 64 capture attempts are skipped), and captures refused within 64 rounds of a prefill round evict
  nothing (`TF_DSV41_GRAPH_DIP_ROUNDS`).
- **NVMe session-index memory drift** (G18). The NVMe session tier's in-RAM index kept every parked entry's token ids as
  a Python `list[int]` (~36 bytes a token): +0.4 GiB/h of anonymous memory a rank under agent traffic, and 0.5-2.5 GiB
  a rank once the 128 GB tier fills (the slow drift seen since G6). The index now keeps (length, page chain, the < 256
  tokens past the last full page). RssAnon slope after the fix: -0.4 GiB/h.
- **Fail fast across both ranks** (G17-G18, `TF_DSV41_FAILFAST=1`, default). An exception on one rank inside a round
  used to leave the other waiting in an exchange: 120 s (RoCE), forever (NCCL), then the plan link's 300 s, then three
  watchdog ticks. Now both ranks fail the in-flight requests with a 500, tell each other over the plan link's TCP
  connection, and exit with code 70 within ~1-3 s (a CUDA out-of-memory on rank 1: both gone in 3.1 s, the client's
  500 names the error). `scripts/serve.sh watch` heals an exit 70 on its first tick (at most every 2 min).
- **A two-rank, priced memory floor** (G17, `TF_DSV41_FLOOR_PRICE=1`, default). Admission ran on rank 0 only with a
  zero price, so a 299K prompt was admitted at 6.2 GiB on the worker (never consulted) and its own prefill took it to
  3.5. Now rank 1 reports its usable memory every 0.5 s and a prompt is admitted only if its priced prefill transient
  fits on the tighter rank; otherwise it waits.
- **The "empty reply" was a capacity refusal priced too high** (G19). The floor priced an 18K prompt at the full
  2,048-row transient and refused it after 30 s (as an in-stream error: the 200 had gone out). Admission now prices at
  the smallest adaptive step; the soak client records in-stream errors.
- **Adaptive prefill rows** (G19, `TF_DSV41_PREFILL_ADAPT=1`, default). Rank 0 picks each round's prompt rows (2,048 /
  1,024 / 512) from the tighter rank's memory, so 2,048-row windows (+13-16% prefill) no longer push the worker under
  the floor in long prompts. Bit-identical outputs at any row count.
- **Fail-fast exit code race** (G18): rank 1 could exit 1 instead of 70 when rank 0 died first, which the watchdog's
  fast heal did not recognise.
- **Image input on CUDA** (G15): the ViT's attention handed 3-D tensors to the fused SDPA kernels (every image -> HTTP
  500); a typed `<｜deepseek_image｜>` in text is escaped instead of refused.
- **Build and packaging** (this update): the image build failed on `xgrammar.__version__` (xgrammar 0.2.8 has none;
  the Dockerfile now reads the package metadata); an installed engine lacked `csa2/*.cu` / `*.cpp` (ATTN_CUDA could not
  build) and the `pfdense` headers (PF_DENSE=fused could not build): packaging fix `66d0dcd`, and the Dockerfile checks
  the files; `scripts/pack_engram.py` failed with `KeyError: 'engram_layer_ids'` on the EXL3 packs' configs, which
  nest the text model's keys under `text_config`.
- earlyoom note: with earlyoom running on the nodes (`-m 2,1`), building CUDA extensions beside the loaded weights
  once pushed MemAvailable under its line and it killed both ranks (G16). `scripts/serve.sh prebuild` builds every
  extension before any weights are loaded; keep it that way.

Thanks to **WireLLM** for issue #3 (host memory growth on rank 0 until admission stalled: the graph cache and the
session index above), **ZackO2o** for PR #4 (the missing `csa2` kernel sources in an installed engine) and
**flashosophy** for PR #6, whose four-Spark work surfaced the `xgrammar.__version__` and `text_config` bugs. The fixes
here are our own; the PRs themselves are under review.

## New levers

| lever | window | what | measured | in the config |
| --- | --- | --- | --- | --- |
| `TF_DSV41_PLAN_LINK=rdma`, `PLAN_PIN` | G14 | the round plan through a RoCE host mailbox, pinned plan threads | with the three below: 1-row window 23.4 -> 21.8 ms; code +3.7%, prose +3.4%, structured +3.3%, C2 +5.4%, C4 +3.3% | on |
| `TF_DSV41_BRANCHES=1` (`_PRIO=side`) | G14 | CSA2 indexer / compressor on a dedicated high-priority side stream | 1-row -0.53 ms over 3 boots | on |
| `TF_DSV41_L2PF_PACE_GBPS=150` | G14 | the L2 prefetch paced beside the exchanges | 1-row -1.09 ms | on |
| `GLM53_TF_ROCE_FAST=1` | G14 | a shorter critical path in the RoCE all-gather kernel | 1-row -0.16, 16-row -0.51 ms | on |
| calibration VERSION 4 | G15 | every verify-table row measured (no fitted lines) | prose +2.8%, the rest flat | default |
| `TF_DSV41_IMAGES=native` | G15-G16 | DeepSeek's ViT + aligner on rank 0, `bias_vl` routing, Engram shut at image positions | VQA 20 / 20; text replies byte-identical to text-only builds | on |
| `TF_DSV41_PF_COPIES=1` | G16-G17 | one prefill weight copy | replay +1.7-3.3%, full +0.2-6.3% | on |
| `TF_DSV41_MHC_PF=1` | G16-G17 | the mHC prefill kernel | replay +3.8-4.7%, full -0.1 to +11.3% | on |
| `TF_DSV41_PF_DENSE=fused` + table | G16-G17 | the dense EXL3 prefill GEMM with the trellis decoded inside it (mma.sync, no fp16 weight workspace), tile table from a sweep | replay +5.4-6.9% with the swept table (+1.5-3.4% with the built-in one); the three together +12.8-13.6% | on |
| `TF_DSV41_FULL_CONE=1` | G17 | full-mode prefill: the decoder runs only over its dependency cone (the last ~2,541 rows), the same bits as plain full | full 32K 853 -> 1,619 alone, 1,828 with the three above (1,024 rows); 2,025 at 2,048 rows | on |
| adaptive 2,048-row prefill | G19 | `PREFILL_CHUNK` / `_ROWS` 2,048 with rows chosen a round from memory (`_ADAPT_GIB=4.5`) | replay 32K 1,996 -> 2,310 | on |
| `TF_DSV41_PF_XOVL`, `PREFILL_TILES`, 4,096-row windows, `SPEC_NUCLEUS`, `XMAP`, `DEPTH_JOINT=2`, `ALLOC_CEIL_GIB`, `SWITCH_MS` | G15-G17 | (built, exact or opt-in) | slower, no gain, or not needed: [`docs/RESULTS.md`](RESULTS.md) section 4 | off |

The dense-prefill tile table (G17's sweep on GB10, 10 shapes): best 68-78 TFLOP/s at 2,048 rows on the wide layers
(Engram 78, `wo_b` 75, shared gate 70, `wq_a` 68), 54-57 on the narrow ones; the whole table is
[`config/pfdense-table.json`](../config/pfdense-table.json) and `results/campaign/G17-20261004/sweep.txt`.

**Still open:** the items under [What is not solved](KNOWN-ISSUES.md).

## Recipe tooling from #61

Speed suites and optional preflight are adapted with stdout/error and JSON credential masking. Credit @jayleaton,
MiaAI-Lab, Coinupbtc and Eduardo Florencio / eduffd. Native-server qualification remains pending.

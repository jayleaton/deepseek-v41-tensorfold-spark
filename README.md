Follow me on X for more updates: https://x.com/jayleaton

Support me here: https://buymeacoffee.com/jayleaton

# DeepSeek-V4.1-Flash-1017 on TensorFold, 2x NVIDIA DGX Spark

![flash17: DeepSeek-V4.1-Flash-1017, EXL3 2.8 bpw, now available](assets/flash17-now-available.png)

A recipe for serving DeepSeek-V4.1-Flash-1017 on two NVIDIA DGX Sparks behind an OpenAI-compatible API. It ships
our EXL3 pack (**flash17**) and a pinned upstream TensorFold native build. The measurements below describe
the previously deployed engine and profile.

| | |
| --- | --- |
| Model | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Pack | **EXL3 2.8 bpw, 203.8 GB**: [`jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw) |
| Hardware | 2x DGX Spark (GB10, 128 GB each), tensor parallel 2 over the 200 Gb/s CX7 link |
| Engine | upstream [TensorFold](https://github.com/ashhart/TensorFold) at [`config/tensorfold.rev`](config/tensorfold.rev), plus this recipe's [`patches/`](patches/) |
| Serving | 1M context, four slots (or [eight slots of 192K](results/c8-slots-20261114/README.md) for more chats at once, or an opt-in [load-adaptive window](docs/OPERATIONS.md#adaptive-context-window): eight slots, 1M each for 1-4 active chats, down to a 256K floor), vision (native image input), tool calling, structured output, built-in Python tool ([compute lane](docs/OPERATIONS.md#compute-lane-tf_dsv41_compute_lane-on-in-the-flash17-profile)) |

This branch builds the engine the pair serves today (G, `6c4eeccda`) plus the Qwen recipe's Compute Lanes commits.
The engine is upstream TensorFold `f212eeabd` (on upstream `main`, 2026-11-09) with patches `0001`-`0096` applied
([ENGINE](docs/ENGINE.md#the-patch-series)): `0001`-`0072` are the content of `6c4eeccda` except for 24 reworded
comment lines, and `0073`-`0087` carry the runner's digit stops, the quoted rule, the stops receipt, the thinking-only
scope and the compute lane's think-block fixes over from the Qwen recipe ([ENGINE](docs/ENGINE.md#compute-lanes-from-the-qwen-recipe-0073-0087)); `0088` fixes a DSpark staging panic with more than 12 live slots ([ENGINE](docs/ENGINE.md#dspark-staging-alignment-0088)), `0089` adds the load-adaptive context window ([ENGINE](docs/ENGINE.md#adaptive-context-window-0089)), `0090` makes identical short prompts repeat exactly under replay prefill ([ENGINE](docs/ENGINE.md#replay-prefill-repeats-short-prompts-0090)), `0091` keeps the thinking-only runner out of the answer at the end of thinking ([ENGINE](docs/ENGINE.md#the-thinking-only-runner-stops-at-the-think-close-0091)), `0092` tunes `sm_121` `x3gm` v3 defaults and skips redundant RoCE CQ polls while links are idle ([ENGINE](docs/ENGINE.md#sm_121-x3gm-v3-defaults-and-idle-roce-cq-polling-0092)), `0093` retains the 4K prefill workspace above a dedicated retain floor with low-memory eviction and caps sub-4K replay tails to AOT shapes ([ENGINE](docs/ENGINE.md#4k-prefill-workspace-retention-and-aot-aligned-replay-tails-0093)), `0094` eliminates `sm_121` register spills in `x3ld` expert decode, elides dead `s.ex.y` writebacks, and extends `router_narrow` prefetching to 5-8-row verification windows ([ENGINE](docs/ENGINE.md#zero-spill-sm_121-x3ld-decode-and-expert-epilogue-fusions-0094)), `0095` routes `head`, `engram.wkv`, and `dspark.main_proj` onto `dense3` while fusing `r1` DSpark draft passes to cut 23 launches per draft round ([ENGINE](docs/ENGINE.md#in-place-dense3-routing-and-dspark-r1-pass-fusions-0095)), and `0096` adds opt-in non-displacing linear tail extension (`TF_DSV41_TAIL_RECYCLE`) after DSpark's 5-draft MTP chain to speed up verbatim continuation without displacing head drafts or disabling `TF_DSV41_SPEC_DRAFT=1` ([ENGINE](docs/ENGINE.md#non-displacing-linear-tail-extension-after-dspark-mtp-0096)). Against the previous recipe engine (`12257eb51`, upstream
`0d51120a8` plus 207 patches) it brings 2,517 newer upstream commits (among them tool-call ids keyed over the
request, so a replay names its calls again; opt-in chunked prefill admission for long prompts;
`TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS`; and Engram shards whose direct reads refuse a sector read buffered instead of
failing) and the G line's changes: the compute lane and the in-thinking runner in TensorFold's shared core, with generic
`TF_COMPUTE_LANE*` / `TF_RUNNER*` names (the profile's `TF_DSV41_*` names still work as aliases), engine-owned reply
bytes that survive every strip at each format's own call openers, and `TF_DSV41_ENGRAM_READERS`. It keeps the previous
engine's DeepSeek work: IDX_SPLIT, IDX_IOTA, ROT_FOLD, KV_MIRROR, session checkpoints for rewritten histories (#80),
the NVMe session-restore fix (#86), and undeclared tool calls returned whole. `TF_DSV41_RUNNER_SPEC_HOLD` is not in
this engine. The image adds the CUDA 13.3 forward-compatibility layer G serves on
([`scripts/build-compat-image.sh`](scripts/build-compat-image.sh)). The flash17 profile's default is the in-thinking
"tool-full" profile, whose runner and trust guide run for every thinking chat whatever the client sends (the built-in
tool only when its reply has room for a call); it needs the runner image (`scripts/build-runner-image.sh`). The
measured lane-only arm is an opt-in block. The build fetches the upstream commit from
[`config/tensorfold.repo`](config/tensorfold.repo) and applies the series; a local checkout or bundle of upstream also
works. The previous engine is the recipe's previous commit (`0001`-`0207` on `0d51120a8`). See [ENGINE](docs/ENGINE.md).

The pair has served this engine (G) since 2026-11-12; the spot checks below ran on earlier engines of this recipe.
On the 2026-10-29/30 spot checks against the previous engine, H passed every correctness gate, with 0 token
differences. It was at parity on 8K prefill (1.06×), 1-stream decode (1.00×) and auto tools (1.02×); 4-stream decode
was 0.97×. The details are in [ENGINE](docs/ENGINE.md#results-at-this-pin-2026-10-2930). Full engine/pack/device
qualification is still pending, and the historical production results below do not qualify this pin.

> **Work in progress.** Measured on one pair of Sparks. Read [what is not solved](docs/KNOWN-ISSUES.md) before
> relying on it.

## Results

**Tasks.** 356 matched items (pass@1, greedy, thinking on, effort high), against Mia-AiLab's 2.9 bpw pack and
our previous q28-v2 pack:

| Suite | flash17 | Mia 2.9 bpw | q28-v2 |
| --- | ---: | ---: | ---: |
| HumanEval+ | 34 / 40 | 34 / 40 | 33 / 40 |
| MBPP+ | 50 / 60 | 49 / 60 | 50 / 60 |
| MMLU-Pro STEM | 93 / 100 | 91 / 100 | 90 / 100 |
| MATH-500 | 36 / 40 | 36 / 40 | 36 / 40 |
| SciCode (first step) | 6 / 10 | 6 / 10 | 5 / 10 |
| LiveCodeBench | 16 / 20 | 13 / 20 | 13 / 20 |
| BFCL | 39 / 40 | 39 / 40 | 39 / 40 |
| Tool chains | 6 / 6 | 6 / 6 | 4 / 6 |
| MGSM | 40 / 40 | 40 / 40 | 40 / 40 |

Small samples: every paired 95 % confidence interval includes zero, so these show no statistically significant
difference. Intervals, method and limits are in [FLASH-1017](docs/FLASH-1017.md#task-results-356-items).

**Retention of the 1017 release, as served** (top-1 agreement with the release, with the serving expert pruning):
code **95.17 %**, science **94.93 %**, tools **87.64 %**. The full table, with KL and the other packs:
[FLASH-1017](docs/FLASH-1017.md#fidelity-to-the-release-retention-as-served).

**Speed** at the recommended profile (2.1M pool, 2100 MHz cap), single stream: short decode **87.9 tok/s**; decode
after a 32K / 131K prompt 64.1 / 64.9 tok/s; prompt tokens over time to first token 2,349 / 2,198 tok/s (TTFT includes
HTTP and admission). q28-v2's earlier measurements, under a different clock and its 3.0M pool, were 85.75, 66.7 / 64.5
and 2,630 / 2,460; not a matched A/B. Details: [FLASH-1017](docs/FLASH-1017.md#speed).

**Images and agents** at the recommended profile: VQA 20 / 20 plus 3 / 3 `image_url` probes; a clean OpenCode
session passed (7 valid tool calls, normal stop).

## Quick start

The full guide is [ZIG-SERVE](docs/ZIG-SERVE.md). Build the image and the per-rank assets as it describes, then:

```bash
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
cd deepseek-v41-tensorfold-spark
scripts/build-native.sh -t tensorfold-dsv41:local                                    # the engine at the pin
scripts/build-runner-image.sh tensorfold-dsv41:local -t tensorfold-dsv41:local-runner  # + runner assets (downloaded, sha256-checked)
scripts/build-compat-image.sh tensorfold-dsv41:local-runner -t tensorfold-dsv41:local-compat  # + CUDA 13.3 forward compat
hf download jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw --local-dir /srv/models/flash17   # both nodes
cp config/prod-zig-flash17.env.example config/prod-zig.env && $EDITOR config/prod-zig.env    # both nodes
scripts/run-zig.sh 1 --check-aot   # after generating assets; compare both rank identities before starting
```

- Fill in the node paths and link settings from
  [`config/prod-zig-flash17.env.example`](config/prod-zig-flash17.env.example) and keep its engine settings. It needs
  the **2.1M-token pool** (`TF_DSV41_POOL_TOKENS=2100000`). With q28-v2's 3.0M pool this pack goes under the 4 GiB
  memory floor during 4K prefills ([why](docs/FLASH-1017.md#memory-the-21m-pool)).
- Pack the **1017 Engram shards** with `scripts/pack_engram.py` ([Engram setup](docs/INSTALL.md#engram-source-setup-68), with
  `deepseek-ai/DeepSeek-V4.1-Flash-1017` as the source); the September shards do not match this pack.
- We suggest a 2100-2200 MHz GPU clock cap (`nvidia-smi -lgc 300,2100`) to help with temperature control.
- Check the answer to `What is 17 * 23?` is 391 before serving traffic.

## Rollback to q28-v2

The previous pack, q28-v2
([`jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw)),
keeps its own unchanged profile, [`config/prod-zig.env.example`](config/prod-zig.env.example) (September Engram shards,
3.0M pool). Stop rank 0, then start both ranks with that config:
[FLASH-1017, rollback](docs/FLASH-1017.md#rollback-to-q28-v2). Its measurements are in
[PREVIOUS-RESULTS](docs/PREVIOUS-RESULTS.md).

## Documentation

| | |
| --- | --- |
| [FLASH-1017](docs/FLASH-1017.md) | the flash17 pack: profile, memory, task results, retention, rollback |
| [ZIG-SERVE](docs/ZIG-SERVE.md) / [ZIG-RESULTS](docs/ZIG-RESULTS.md) | Zig build, TP=2 launch, exact settings, q28-v2 comparisons |
| [PREVIOUS-RESULTS](docs/PREVIOUS-RESULTS.md) | q28-v2 kit results and the historical 2.9 bpw Python vs vLLM tables |
| [INSTALL](docs/INSTALL.md) | native requirements, weights and Engram shards |
| [API](docs/API.md) / [IMAGES](docs/IMAGES.md) | endpoints, thinking and effort, image input |
| [OPERATIONS](docs/OPERATIONS.md) | settings, memory gates, the optional thermal and memory guard, turning each lever off |
| [SECURITY](docs/SECURITY.md) | where keys live, which processes hold them, what the output filter promises |
| [METHOD](docs/METHOD.md) / [RESULTS](docs/RESULTS.md) / [BENCHMARKS](docs/BENCHMARKS.md) | how it was measured, every table, how to rerun |
| [CHANGELOG](docs/CHANGELOG.md) | bug fixes and new levers since G13 |
| [KNOWN-ISSUES](docs/KNOWN-ISSUES.md) | what is not solved |
| [PROJECT](docs/PROJECT.md) / [ENGINE](docs/ENGINE.md) / [ARCHITECTURE](docs/ARCHITECTURE.md) / [DECODE](docs/DECODE.md) | patches, layout, model split, decode roofline |
| [campaign/](docs/campaign/README.md) | the development log, windows G1-G19 |

## Credits

Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart (ashhart), and on
[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)'s model, papers and code. Measured against
Mia / MiaAI-Lab's [2x DGX Spark kit](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks) and
[2.9 bpw pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw). EXL3 is by
[turboderp / ExLlamaV3](https://github.com/turboderp-org/exllamav3). Every contributor, project and benchmark we used
is credited in [CREDITS](docs/CREDITS.md).

## Licensing

This project's code, patches, scripts, benchmarks and docs: **Apache License 2.0** ([`LICENSE`](LICENSE),
[`NOTICE`](NOTICE)). TensorFold, the added files, the adapted kernels, the base image and the model weights each keep
their own terms: [`docs/LICENSING.md`](docs/LICENSING.md).

HTTP tooling: [bench/speed.py](bench/speed.py) and [scripts/preflight.py](scripts/preflight.py); see [BENCHMARKS](docs/BENCHMARKS.md).

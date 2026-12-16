# Native CUDA serving (DGX Spark and RTX TP=X)

This branch wires upstream TensorFold's `dsv41-serve` build target. Read [ENGINE](ENGINE.md) before use: the current
pin includes flash17 `dsq-1` admission but is not device/pack qualified. Historical rates and profiles describe
the previous deployed engine. Do not bypass checkpoint admission or treat this guide as a new serving receipt.

## Build

```bash
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
cd deepseek-v41-tensorfold-spark
scripts/build-native.sh -t tensorfold-dsv41:local   # fetches config/tensorfold.rev from config/tensorfold.repo, applies patches/
# or, from a local engine checkout or bundle instead of the network (see ENGINE):
# TENSORFOLD_SOURCE=/absolute/TensorFold scripts/build-native.sh -t tensorfold-dsv41:local
# TENSORFOLD_SOURCE=/absolute/tensorfold.bundle scripts/build-native.sh -t tensorfold-dsv41:local
# the default profile's image: the in-model runner layer over it, with its circuit and graph bank downloaded from
# config/runner-assets.release and checked against config/runner-assets.sha256 (docs/compute-lane.md, "Runner image")
scripts/build-runner-image.sh tensorfold-dsv41:local -t tensorfold-dsv41:local-runner
scripts/check-zig-image.sh tensorfold-dsv41:local-runner
# the CUDA 13.3 forward-compatibility layer the pair serves on (ENGINE, "CUDA forward compatibility"); the driver files
# come from NVIDIA's NGC PyTorch 26.07 container (pulled by digest) and are checked against docker/compat/
scripts/build-compat-image.sh tensorfold-dsv41:local-runner -t tensorfold-dsv41:local-compat
docker save tensorfold-dsv41:local-compat -o build-native-image.tar
```

The flash17 profile's default (the in-thinking compute profile) needs the runner layer; set `IMAGE` to
`tensorfold-dsv41:local-compat` (the runner image on the CUDA 13.3 compat driver, as the pair serves;
`tensorfold-dsv41:local-runner` is the same engine on the host driver).
`tensorfold-dsv41:local` alone serves the rollback profile and the profile's arm L block. Transfer the image to the
worker and `docker load -i build-native-image.tar`. Both nodes must have the same image
content and runtime config, an `org.tensorfold.revision` label matching `config/tensorfold.rev` and an
`org.tensorfold.tree` label matching `config/tensorfold.tree`. The pair identity
hashes the image's ordered layer digests, platform and runtime config (`Env`, `Entrypoint`, `Cmd`, `Shell`, `User`,
`WorkingDir`, `StopSignal`, `Volumes`, `ExposedPorts`, `Healthcheck`, `Labels`), so an image that differs only by a
baked-in `ENV` or entrypoint is refused; only the digest is printed. The image ID is not compared: Docker's containerd image store reports the manifest digest and
overlay2 the config digest, so one loaded image has two IDs on a mixed pair. Build on the target architecture (`aarch64` or `x86_64`) with Docker/NVIDIA build tools.
`ARCH` / `ZIG_TARGET` / `ZIG_CPU` are auto-derived from `TARGETARCH` / `uname -m` (`aarch64-linux-gnu`
with `baseline+sha2+aes` on ARM64; `x86_64-linux-gnu` with `baseline` on x86_64; override with
`--build-arg ZIG_CPU=x86_64_v3` if desired).
`--build-arg CUDA_SM=<80|89|90|120|121>` (or env `CUDA_SM=...`, default `121` for DGX Spark) sets
the target SM for both `tp_mailbox.fatbin` and `-Dsm=...` (DeepSeek-V4.1's native CUDA kernels
require `sm >= 90` — `90`, `120`, `121`; `sm_80`/`sm_89` are refused at runtime with
`DeepSeekRequiresSm90`, and `release_fp8` checkpoints require `sm_121a`).
`--build-arg ZIG_URL=<compiler-url>` (and optional `ZIG_SHA256=<hex>`) selects an exact compiler
archive if the default pinned `0.17.0` URL is unavailable.
The runtime verifies `libcublas.so.13.6.0.2` and `libcublasLt.so.13.6.0.2` against pinned
per-architecture SHA-256 digests (`aarch64` and `x86_64`), plus the full NEEDED-chain and
userspace `mlx5` provider check; that check must also pass on a loaded image.

```bash
# Example: build on x86_64 for RTX PRO 6000 Blackwell (sm_120)
CUDA_SM=120 scripts/build-native.sh -t tensorfold-dsv41:sm120
# (equivalently: scripts/build-native.sh --build-arg CUDA_SM=120 -t tensorfold-dsv41:sm120)
scripts/check-zig-image.sh tensorfold-dsv41:sm120
```

## Configure

Copy `config/prod-zig-flash17.env.example` to ignored `config/prod-zig.env` on each node. Set IMAGE, model/Engram/assets,
prepared/state/cache paths, master address and NIC/HCA names. Keep pack, engine settings and image content identical.
Use each pack's own prepared/session/calibration directories. Copy `config/pfdense-table.json` into `CACHE_DIR`
when retaining the candidate profile's dense-table setting. The q28-v2 rollback profile stays separate.
The historic 1M/four-slot profile is a candidate for the new pin; preserve the memory floors and qualify it before use.

Profiles use the engine's own setting names (`config/tensorfold-settings.txt`); the launcher refuses renamed ones.
`TF_DSV41_THINKING=0` and `TF_DSV41_DEFAULT_EFFORT` become the head's `--no-thinking` and `--reasoning-effort` flags.
`TF_DSV41_GRAMMAR=1` (the engine default) builds grammar masks on every rank for `response_format` and
required or named `tool_choice`; `0` refuses those requests, and any other value stops the boot. Both ranks hash it.
`TF_TP_ROCE_HCA` selects the rank-local RDMA port when more than one peer is cabled. It is forwarded unchanged,
including a value supplied from the caller environment. Credit: @rootsbymenda, #63. The launcher also keeps both-rank
`NCCL_CUMEM_ENABLE=0` / `NCCL_CUMEM_HOST_ENABLE=0` defaults from #41. Set topology only in ignored local config.
`TF_DSV41_STALL_EXIT_S` (off by default; 300 recommended for unattended TP2) makes a stalled pair exit instead of
wedging; see [OPERATIONS](OPERATIONS.md#stalled-engine-exit-tf_dsv41_stall_exit_s-off).

## Generate runtime assets

There are four independent inputs:

1. Pack config, tokenizer, index and all referenced EXL3 shards, byte-identical on both nodes.
2. Engram **weight** shards from that pack's original release, rank-specific on local NVMe; see [INSTALL](INSTALL.md).
3. `rope.bin`: `DSV41RP1`, two fp32 `[context + 2048, 64]` tables from the retained build-only reference arithmetic.
4. Native `engram-token-map.bin` (`DSENGR01`), `sigs.json`, exact-environment `needs.json` and a complete `aot/`.

The token map is produced by the pinned upstream `zig/dsv41_token_map.zig` tool. The pin includes shared
`dsq-1` metadata admission support. Generate and check assets against the actual selected pack; source admission
support alone does not establish complete asset or serving qualification.

RoPE and family Triton AOT still require Python/Torch/Triton in an isolated generator environment.
The generators under `engine/zig/tools/zig` import a build-only Python reference tree, which the pin does not ship.
`scripts/fetch-reference.sh` rebuilds it exactly: TensorFold 0.6.0 at `c4646171`, plus the recipe's three historical
patches read from commit `391d677b` and checked against pinned SHA-256 values. Its `sigs.json` equals the pin's own
`aot-sigs.json` fixture. These produce files consumed by native code; the serving image contains no Python inference
runtime. Keep Triton 3.7.1 and ptxas 13.3.73 and source/toolchain hashes with the assets. A new kernel generator,
including #71, requires separate arithmetic and device qualification and regenerated AOT. Do not silently adopt it
with a recipe update.

```bash
scripts/fetch-reference.sh build/reference    # new directory; a full clone reads the patches from local history
export PY_SOURCE="$PWD/build/reference/src"
set -a; source config/prod-zig.env; set +a    # MODEL_DIR, ASSETS_DIR, STATE_DIR, TF_DSV41_CONTEXT
mkdir -p "$ASSETS_DIR/aot" "$STATE_DIR"
# Obtain the actual patched engine, not the historical engine/zig export, into a fresh directory.
TENSORFOLD_SOURCE="$PWD/build/token-map-source"
bash docker/zig/fetch-source.sh "$(cat config/tensorfold.rev)" "$TENSORFOLD_SOURCE" \
  "$PWD/build/no-local-bundle" "$(cat config/tensorfold.repo)" \
  "$PWD/patches" "$(cat config/tensorfold.patches)" "$(cat config/tensorfold.tree)"
test "$(zig version)" = "$(cat "$TENSORFOLD_SOURCE/.zig-version")"   # 0.17.0 at this pin
(cd "$TENSORFOLD_SOURCE" && zig build dsv41-assets -j1 && \
  zig-out/bin/tf-dsv41-token-map --tokenizer "$MODEL_DIR/tokenizer.json" \
    --config "$MODEL_DIR/config.json" --output "$ASSETS_DIR/engram-token-map.bin")
(cd engine/zig && python tools/zig/triton_fill.py sigs --py "$PY_SOURCE" --out "$ASSETS_DIR/sigs.json")
scripts/run-zig.sh 0 --check-aot   # writes STATE_DIR/aot-needs-r0.json; reports the variants still missing
# rope.bin and engram-token-map.bin are CPU-generated (no --arch flag; generate rope.bin on the serving host's CPU).
# Triton AOT cubins are SM-specific: set CUDA_SM (default 121) and keep a separate ASSETS_DIR per SM (e.g. assets-sm120).
(cd engine/zig && python tools/zig/triton_fill.py compile --py "$PY_SOURCE" --needs "$STATE_DIR/aot-needs-r0.json" \
  --options tools/zig/dsv41_triton_options.json --arch "${CUDA_SM:-121}" --have "$ASSETS_DIR/aot" --out "$ASSETS_DIR/aot")
PYTHONPATH="$PY_SOURCE" python engine/zig/tools/zig/dsv41_rope_tables.py --config "$MODEL_DIR/config.json" \
  --out "$ASSETS_DIR/rope.bin"   # rows: TF_DSV41_CONTEXT + 2048
```

The `set -a` line leaves the profile's settings exported in that shell, and `scripts/run-zig.sh` forwards engine
settings from the calling shell as well as from `CONFIG`; a setting `CONFIG` does not assign keeps the shell's value.
Launch from a new shell (or one that sourced the same profile). The launcher warns about every engine setting that
comes from the shell rather than `CONFIG`, and `--effective-profile` marks it `[caller]`. Every shipped profile sets
all the compute-lane and runner names, so switching between them does not carry those over.

`TF_REFERENCE_FETCH=1 pytest tests/scripts/test_reference_source.py` repeats the fetch on a clean host and generates
`rope.bin` and `sigs.json` from it when Torch and Triton are installed.

Enumerate with the actual native image and serving environment. `scripts/run-zig.sh N --check-aot` runs host-only
`tf-dsv41 aot-needs SIGS OUT` with no GPU exposed, then checks every specialization against the local AOT manifest
and required cubins. The native tool takes two file arguments; the old optional third-argument coverage behavior
is not assumed. Regenerate after changing context, slots, prefill, drafting, images or any engine control.

After generating the complete assets, on each node:

```bash
scripts/run-zig.sh 0 --check-aot       # use 1 on the worker
scripts/run-zig.sh 0 --identity        # compare with rank 1: must match
scripts/run-zig.sh 0 --dry-run
scripts/run-zig.sh 0 --effective-profile   # the container's engine settings; credential names only
```

The launcher checks the upstream image label and local directories, RoPE geometry/size, native token-map pack
provenance, rank-specific Engram headers/sizes and AOT cubin presence. The common identity hashes config, tokenizer,
index and common asset manifests plus the effective engine profile, image and transport settings. Verify model and
asset bytes against their release manifests before deploying; these metadata checks do not certify arithmetic or
hash every large weight/Engram file at each boot. Run --check-aot after every setting change.

`--identity` must print the same hash on both ranks; `serve.sh` preflight refuses the pair otherwise. Its inputs:

- the engine revision and the image's layer digests;
- the model config, tokenizer and weight index, and the common assets (`rope.bin`, `engram-token-map.bin`,
  `sigs.json`, `aot/aot.json`); each rank's own Engram shards are checked, but not hashed;
- `TF_COMM_BACKEND`, `TF_TP_MASTER` and `TF_TP_PORT`;
- every other forwarded engine setting (`config/tensorfold-settings.txt`), except `NCCL_*` and the rank-local
  settings below.

The engine's own transport digest (`Config.digest` in `fabric/tp/config.zig`: world size, backend,
`TF_TP_MAILBOX_MAX_KB`, `TF_TP_ROCE_CHUNKED_KB`, `TF_TP_FAILFAST`, `TF_TP_ROCE_WIRE`, `TF_TP_ROCE_FALLBACK`,
`TF_GRAPH_CACHE`) is only the minimum the ranks agree on after they connect. It is not the full list of what
must match to start. `Session.open` (`fabric/tp/tp.zig`) first runs `Bootstrap.open`: rank 0 listens on the
plan port and rank 1 connects to `TF_TP_MASTER` on it (`TF_TP_PLAN_PORT`, default `TF_TP_PORT` + 7). Mismatched
ports never reach the digest compare; rank 1 just waits out its plan-connect timeout. So the identity treats a
setting as common, including `TF_TP_PLAN_PORT`, `TF_TP_ROCE_HCAS`, `TF_TP_ROCE_TC` and the test switches
(`TF_TP_ALLOW_HOST_ONLY`, `TF_TP_LOCAL`, `TF_TP_STATS`, `TF_TP_TRACE`), unless the engine source shows it is
per-rank.

Rank-local settings are forwarded with their values but may differ per node. The engine source shows each is
per-rank:

- **placement on this host:** `TF_TP_ROCE_CPU` (the RoCE proxy thread), `TF_TP_PLAN_PIN`, `TF_TP_ROCE_HCA`,
  `TF_ROCE_HCA`, `TF_ROCE_GID_INDEX`, `TF_NCCL_LIB`;
- **the fast path's local tuning:** `TF_TP_ROCE_FAST`, `TF_TP_ROCE_POLLERS`, `TF_TP_ROCE_STAGGER_NS`,
  `TF_TP_ROCE_BLOCKS`, and the follower's plan polling `TF_TP_PLAN_LINK` and `TF_TP_PLAN_SPIN_US`;
- **this rank's own waits:** `TF_TP_PLAN_TIMEOUT` (the bootstrap deadline of each rank), `TF_TP_MAILBOX_TIMEOUT_S`,
  `TF_TP_FAILFAST_GRACE_S`, and `TF_TP_PEER_MEM_S` (rank 1's report period; rank 0 polls with no timeout).

The lists are `TRANSPORT_COMMON` and `RANK_LOCAL` in `scripts/engine_settings.py`. With `TENSORFOLD_SOURCE` set,
tests check them against the pinned engine: the digest fields, the `Config` fields `Bootstrap.open` reads, and
that only the bootstrap runs before the digest compare.

## Start and stop

Start `scripts/run-zig.sh 1` on the worker, then `scripts/run-zig.sh 0` on the head. These launch `tf-dsv41 follow`
and `tensorfold-dsv41 serve`; inspect the boot logs, `/health` and `/v1/models`, then check a real answer with
`scripts/canary.py`. A live container alone is insufficient. Stop rank 0 with enough time for the native drain:

```bash
docker stop -t 80 tensorfold-zig-r0
```

Observe rank 1 exiting on its node. A custom `CONTAINER_PREFIX` changes both names consistently. Native health,
wire semantics and fail-fast behavior belong to the selected engine; no retired Python stall watchdog is implied.
See [OPERATIONS](OPERATIONS.md) for supervisor and optional guard behavior.

## Single-host and multi-host RTX `TP=X`

Copy `config/prod-zig-rtx-pro6000-tp2.env.example` to ignored `config/prod-zig.env` for single-host
RTX deployments without InfiniBand (default example: 2x RTX PRO 6000 Blackwell `sm_120`, `x86_64`,
`TP=2`, PCIe, `1M` context, `TF_COMM_BACKEND=mailbox` over pinned host `/dev/shm` via `--ipc=host`
with `TF_TP_INBOX=host`, or `TF_COMM_BACKEND=nccl`).

- **GPU subset selection:** set `GPU_DEVICES=0,1` (or `CUDA_VISIBLE_DEVICES`; default `all`) to
  pass `--gpus '"device=0,1"'` and leave busy GPUs untouched. Inside Docker the selected subset is
  numbered `0..N-1`; `scripts/run-zig-local.sh` binds rank `r` to logical `TF_TP_DEVICE=r`.
- **Optional InfiniBand:** `scripts/run-zig.sh` passes `--device /dev/infiniband` and requires
  `NCCL_IB_HCA` / `NCCL_SOCKET_IFNAME` only when `TF_COMM_BACKEND=roce`, and refuses `roce` cleanly
  when `/dev/infiniband` is absent. For `nccl` and `mailbox`, `TF_TP_ROCE_*`, `TF_ROCE*`, and
  `NCCL_IB_HCA` are not forwarded.
- **GB10-only flags:** `TF_CUDA_HOST_WFE` is gated strictly on `aarch64` (never passed on `x86_64`).
  `TF_DSV41_L2PF_PACE_GBPS=150` is omitted on non-GB10 / non-`sm_121` hosts, and the RTX example
  sets `TF_DSV41_L2PF=0` (because the engine's `l2pf` emitter currently fixes 150 GB/s when enabled).
- **Scaling `TP=X`:** set `TF_TP_WORLD` to `1`, `2`, `4`, or `8` (divisors of `heads=64`,
  `o_groups=8`, and 24 Engram heads), pack Engram with `--world X`, and re-run `--check-aot`.
  For `TP=4` or `TP=8`, use `TF_COMM_BACKEND=nccl` (the engine's `mailbox` defaults to
  `mailbox_ranks=2` and falls back to NCCL above 2 ranks). For `TP=1`, set `TF_COMM_BACKEND=nccl`
  and `TF_DSV41_KV_SPLIT=0`.
- **SM-specific Triton AOT cubins:** on first run for a new SM (e.g. `CUDA_SM=120`), compile cubins
  into a fresh `ASSETS_DIR` with `triton_fill.py compile --arch "${CUDA_SM:-121}"` (do not reuse
  `sm_121` cubins on `sm_120`).

```bash
# Single-host TP=X lifecycle (shared CONFIG, MODEL_DIR, ENGRAM_DIR, ASSETS_DIR, STATE_DIR, CACHE_DIR)
scripts/run-zig-local.sh --dry-run
scripts/run-zig-local.sh --check-aot
scripts/run-zig-local.sh --identity
scripts/run-zig-local.sh              # foreground rank 0 + detached followers (stops followers on exit)
scripts/run-zig-local.sh --detach     # all ranks detached
scripts/run-zig-local.sh stop         # stops rank 0 first (graceful drain), then remaining ranks
```

For multi-host RTX rigs (Ethernet/RoCE), run `scripts/run-zig.sh <rank>` on each host with the
rank-0 IP in `TF_TP_MASTER`, `TF_TP_LISTEN` set to rank 0's bind IP, `NCCL_SOCKET_IFNAME` set to
the link interface, `TF_COMM_BACKEND=nccl` (or `roce` with `NCCL_IB_HCA` and `/dev/infiniband`),
and `TF_RANK_SECRET_FILE` pointing to a shared owner-only mode-`0600` file outside the checkout and
data directories (name it without credential labels such as `key`/`secret`, e.g. `rank-group`;
`scripts/run-zig.sh` validates it and bind-mounts it read-only at `/run/tensorfold/rank-key` on
every rank; required by `1ce28b9630` for non-loopback bootstrap, not needed for single-host
loopback).

## Optional preflight

`PREFLIGHT=1` runs `scripts/preflight.py` before starting a rank. Exit 1 warnings remain visible; exit 2 failures
stop startup. Native health shapes or graph-floor fields that are absent are explicitly unmeasured. This helper
does not certify the checkpoint or justify growing its pool.

For head-driven preflight/start/stop/status/watch commands, configure the worker
checkout and config paths and follow [native operations](OPERATIONS.md#native-pair-lifecycle-and-watchdog-58).
`serve.sh` uses the native launcher for both ranks; original source-checkpoint
transfer is unnecessary when [rank 1 is packed on the head](INSTALL.md#pack-rank-1-on-the-head-then-copy-the-output-69).

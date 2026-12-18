#!/usr/bin/env bash
# Run one native rank with the reviewed engine, pack, profile and rank assets.
{ set +x; } 2>/dev/null
safe_dir=${BASH_SOURCE[0]%/*}
[[ "$safe_dir" != "${BASH_SOURCE[0]}" ]] || safe_dir=.
source "$safe_dir/safe_shell.sh"
export CONFIG=${CONFIG:-config/prod-zig.env}
[[ "$CONFIG" == /* ]] || CONFIG="${safe_exec%/*}/../$CONFIG"
# Carry intent, never the credential, through sanitized nested launchers.
[[ -z "${TENSORFOLD_API_KEY:-}" ]] || export TF_NATIVE_REQUIRE_FILE=1
safe_main "${BASH_SOURCE[0]}" "$@"
set -euo pipefail
cd "${safe_exec%/*}/.."
rank=${1:?usage: run-zig.sh RANK [--dry-run|--effective-profile|--identity|--check-aot|--detach]}
[[ "$rank" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'rank must be a non-negative integer' >&2; exit 2; }
mode=${2:-}
case "$mode" in ''|--dry-run|--effective-profile|--identity|--check-aot|--detach) ;; *) echo 'unknown launch option' >&2; exit 2 ;; esac
config=${CONFIG:-config/prod-zig.env}
[[ -f "$config" ]] || { echo 'configuration missing; copy a native profile to CONFIG' >&2; exit 2; }
caller_tp_device=${TF_TP_DEVICE:-}
set -a
source "$config" >/dev/null 2>&1
{ set +x; } 2>/dev/null
set +a
safe_credentials || exit $?
world=${TF_TP_WORLD:-2}
if ! [[ "$world" =~ ^[1-9][0-9]*$ ]] || (( world < 1 || world > 64 )); then
    echo 'TF_TP_WORLD must be an integer in 1..64' >&2; exit 2
fi
(( rank < world )) || { echo "rank must be in 0..$((world - 1)) for TF_TP_WORLD=$world" >&2; exit 2; }
comm_backend=${TF_COMM_BACKEND:-roce}
case "$comm_backend" in roce|nccl|mailbox) ;; *) echo 'TF_COMM_BACKEND must be roce, nccl or mailbox' >&2; exit 2 ;; esac
tp_device=${caller_tp_device:-${TF_TP_DEVICE:-0}}
if ! [[ "$tp_device" =~ ^(0|[1-9][0-9]*)$ ]] || (( tp_device > 63 )); then
    echo 'TF_TP_DEVICE must be an integer in 0..63' >&2; exit 2
fi
gpu_devices=${GPU_DEVICES:-${CUDA_VISIBLE_DEVICES-all}}
if [[ "$gpu_devices" == all ]]; then
    gpu_arg=all
elif [[ "$gpu_devices" =~ ^[0-9]+(,[0-9]+)*$ || "$gpu_devices" =~ ^(GPU|MIG)-[0-9a-fA-F-]+(,(GPU|MIG)-[0-9a-fA-F-]+)*$ ]]; then
    gpu_arg="\"device=$gpu_devices\""
    IFS=',' read -r -a gpu_list <<< "$gpu_devices"
    if (( tp_device >= ${#gpu_list[@]} )); then
        echo "TF_TP_DEVICE=$tp_device is out of range for GPU_DEVICES=$gpu_devices (container sees logical devices 0..$((${#gpu_list[@]} - 1)))" >&2
        exit 2
    fi
else
    echo 'GPU_DEVICES must be all, a comma-separated list of GPU indices, or GPU/MIG UUIDs' >&2
    exit 2
fi
[[ -z "${CUDA_SM:-}" || "$CUDA_SM" =~ ^[0-9]+$ ]] || { echo 'CUDA_SM must be numeric (e.g. 90, 120, 121)' >&2; exit 2; }
serving=0
if [[ "$rank" == 0 && "$mode" != --check-aot && "$mode" != --identity ]]; then serving=1; fi
if [[ "$serving" == 1 && ( -n "${TENSORFOLD_API_KEY:-}" || "${TF_NATIVE_REQUIRE_FILE:-0}" == 1 ) && -z "${NATIVE_AUTH_FILE:-}" ]]; then
    echo 'native authentication requires NATIVE_AUTH_FILE; move TENSORFOLD_API_KEY out of CONFIG into an owned mode-0600 file' >&2
    exit 2
fi
required_keys=(IMAGE MODEL_DIR ENGRAM_DIR ASSETS_DIR PREPARED_DIR STATE_DIR CACHE_DIR)
if (( world > 1 )); then
    required_keys+=(TF_TP_MASTER)
else
    TF_TP_MASTER=${TF_TP_MASTER:-127.0.0.1}
fi
if [[ "$comm_backend" == roce ]]; then
    required_keys+=(NCCL_SOCKET_IFNAME NCCL_IB_HCA)
fi
for key in "${required_keys[@]}"; do
    [[ -n "${!key:-}" && "${!key}" != *'<'* ]] || { echo "set required native setting $key" >&2; exit 2; }
done
host_arch=$(safe_capture names uname -m)
is_gb10=0
if [[ ( "$host_arch" == aarch64 || "$host_arch" == arm64 ) && "${CUDA_SM:-121}" == 121 ]]; then
    is_gb10=1
fi
rev=$(safe_capture revision cat config/tensorfold.rev)
# The engine tree the recipe's patch series gives on that upstream commit (scripts/build-native.sh).
tree=
[[ ! -f config/tensorfold.tree ]] || tree=$(safe_capture revision cat config/tensorfold.tree)
export TF_EXPERIMENTAL=deepseek
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export NCCL_CUMEM_HOST_ENABLE=${NCCL_CUMEM_HOST_ENABLE:-0}
envs=()
# Enumerate names only; never pipe credential values through an environment dump.
# The pinned engine's own setting names (config/tensorfold-settings.txt) are forwarded;
# a renamed or removed setting is refused rather than silently left at its default.
forward_names=$(compgen -v | safe_capture names python3 scripts/engine_settings.py forward) || exit 2
values=()
while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    values+=("${!key}")
    if [[ "$comm_backend" != roce ]]; then
        case "$key" in TF_TP_ROCE_*|TF_ROCE|TF_ROCE_*|NCCL_IB_HCA) continue ;; esac
    fi
    export "$key"
    # TF_TP_ROCE_HCA forwarding contributed by rootsbymenda in #63.
    envs+=(-e "$key")
done <<< "$forward_names"
if [[ -n "${TF_CUDA_HOST_WFE:-}" ]]; then
    values+=("$TF_CUDA_HOST_WFE")
    if [[ "$host_arch" == aarch64 || "$host_arch" == arm64 ]]; then
        export TF_CUDA_HOST_WFE
        envs+=(-e TF_CUDA_HOST_WFE)
    else
        export -n TF_CUDA_HOST_WFE
        if [[ "$TF_CUDA_HOST_WFE" != 0 ]]; then
            echo "note: omitting TF_CUDA_HOST_WFE on $host_arch (aarch64 only)" >&2
        fi
    fi
fi
if [[ -n "${TF_DSV41_L2PF_PACE_GBPS:-}" ]]; then
    values+=("$TF_DSV41_L2PF_PACE_GBPS")
    if [[ "$is_gb10" == 1 || "$TF_DSV41_L2PF_PACE_GBPS" != 150 ]]; then
        export TF_DSV41_L2PF_PACE_GBPS
        envs+=(-e TF_DSV41_L2PF_PACE_GBPS)
    else
        export -n TF_DSV41_L2PF_PACE_GBPS
        echo "note: omitting GB10 TF_DSV41_L2PF_PACE_GBPS=150 on non-SM-121 host ($host_arch, CUDA_SM=${CUDA_SM:-unset})" >&2
    fi
fi
if [[ "$is_gb10" == 0 && "${TF_DSV41_L2PF:-0}" == 1 && ( -z "${TF_DSV41_L2PF_PACE_GBPS:-}" || "${TF_DSV41_L2PF_PACE_GBPS:-}" == 150 ) ]]; then
    echo 'warning: TF_DSV41_L2PF=1 uses the engine default 150 GB/s pacing kernel; set TF_DSV41_L2PF=0 on discrete RTX GPUs to disable it' >&2
fi
# Check shell values before the supervisor removes credential aliases from
# child environments. A tainted control must fail, not silently disappear.
[[ ${#values[@]} == 0 ]] || safe_check_argv "${values[@]}" || exit 2
case "${TF_DSV41_DEFAULT_EFFORT:-}" in ''|low|medium|high|xhigh) ;;
    *) echo 'TF_DSV41_DEFAULT_EFFORT must be low, medium, high or xhigh' >&2; exit 2 ;; esac
# The compat image's entrypoint setting (docker/compat/tf-compat-entry), not the engine's: 0 forces the host driver.
case "${TF_CUDA_COMPAT:-}" in ''|0|1) ;;
    *) echo 'TF_CUDA_COMPAT must be 0 or 1' >&2; exit 2 ;; esac
prefix=${CONTAINER_PREFIX:-tensorfold-zig}
[[ "$prefix" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'invalid CONTAINER_PREFIX' >&2; exit 2; }
args=(docker run --rm --init --name "$prefix-r$rank" --gpus "$gpu_arg" --ipc=host --network host)
if [[ "$comm_backend" == roce && "${TF_TP_ROCE_WIRE:-verbs}" != shm ]]; then
    args+=(--device /dev/infiniband)
fi
args+=(--ulimit memlock=-1 --cap-add IPC_LOCK
       --label "org.tensorfold.revision=$rev" --label "org.tensorfold.rank=$rank"
       --label "org.tensorfold.world=$world"
       -v "$MODEL_DIR:/model:ro" -v "$ENGRAM_DIR:/engram:ro" -v "$ASSETS_DIR:/assets:ro"
       -v "$PREPARED_DIR:/prepared" -v "$STATE_DIR:/state" -v "$STATE_DIR/sessions:/sessions"
       -v "$CACHE_DIR:/cache" "${envs[@]}"
       -e "TF_TP_WORLD=$world" -e "TF_TP_RANK=$rank" -e "TF_TP_DEVICE=$tp_device"
       -e "TF_TP_MASTER=$TF_TP_MASTER" -e "TF_TP_PORT=${TF_TP_PORT:-29571}"
       -e "TF_COMM_BACKEND=$comm_backend"
       -e TF_DSV41_ASSETS=/assets -e TF_DSV41_ENGRAM_DIR=/engram
       -e TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin)
[[ -z "${CPUSET_CPUS:-}" ]] || args+=(--cpuset-cpus "$CPUSET_CPUS")
if [[ -n "${DOCKER_SECCOMP:-}" ]]; then
    seccomp_path=$DOCKER_SECCOMP
    [[ "$seccomp_path" == /* ]] || seccomp_path=$PWD/$seccomp_path
    [[ -f "$seccomp_path" ]] || { echo "DOCKER_SECCOMP must be an existing seccomp JSON file: $DOCKER_SECCOMP" >&2; exit 2; }
    args+=(--security-opt "seccomp=$seccomp_path")
fi
[[ -z "${TF_CUDA_COMPAT:-}" ]] || args+=(-e "TF_CUDA_COMPAT=$TF_CUDA_COMPAT")
check_secret_mount() {
    local var=$1 path=$2 dest=$3 example=$4
    # A file named like a credential label (api-key, secret) makes the mount argument
    # "<path>:/run/...:ro" read as "name: value", which the argument check refuses; name it here instead.
    safe_command python3 -c '
import os, stat, sys
var, path, dest, example = sys.argv[1:5]
shared = [os.path.realpath(d) for d in sys.argv[5:] if d]
try:
    if (not os.path.isabs(path) or any(c in path for c in ":\r\n")
            or os.path.realpath(path) != os.path.normpath(path)):
        raise ValueError
    # Owned by the operator, or by root so that only the serving container can read it.
    info = os.lstat(path)
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid not in (os.geteuid(), 0) or not 0 < info.st_size <= 1048576):
        raise ValueError
    # Never inside a directory mounted into other containers or read by diagnostics.
    if any(os.path.commonpath([path, d]) == d for d in shared):
        raise ValueError
except (OSError, ValueError):
    raise SystemExit(f"{var} must be a nonempty regular file with mode 0600, owned by you or root, at an absolute symlink-free path outside the checkout and the model, engram, assets, prepared, state and cache directories")
sys.path.insert(0, "scripts")
from redact import redact_argv
mount = f"{path}:{dest}:ro"
if redact_argv(["-v", mount]) != ["-v", mount]:
    raise SystemExit(f"{var} has a file name that reads as a credential label, so its mount argument would be refused; rename the file, for example to {example}")
' "$var" "$path" "$dest" "$example" "$PWD" "$MODEL_DIR" "$ENGRAM_DIR" "$ASSETS_DIR" "$PREPARED_DIR" "$STATE_DIR" "$CACHE_DIR" || exit 2
}
# Authentication belongs to the head server alone. The native engine reads the
# restricted file itself; neither Docker environment nor argv carries its keys.
if [[ "$serving" == 1 && -n "${NATIVE_AUTH_FILE:-}" ]]; then
    check_secret_mount NATIVE_AUTH_FILE "$NATIVE_AUTH_FILE" /run/tensorfold/auth-keys keys
    args+=(-v "$NATIVE_AUTH_FILE:/run/tensorfold/auth-keys:ro")
fi
# Multi-host TP bootstrap key (read by every rank; mounted read-only, never inside a shared data dir).
if [[ "$mode" != --check-aot && "$mode" != --identity && -n "${TF_RANK_SECRET_FILE:-}" ]]; then
    check_secret_mount TF_RANK_SECRET_FILE "$TF_RANK_SECRET_FILE" /run/tensorfold/rank-key rank-group
    args+=(-v "$TF_RANK_SECRET_FILE:/run/tensorfold/rank-key:ro" -e TF_RANK_SECRET_FILE=/run/tensorfold/rank-key)
fi
args+=("$IMAGE")
if [[ "$rank" == 0 ]]; then
    args+=(tensorfold-dsv41 serve /model --host "${HOST:-localhost}" --port "${PORT:-8000}"
           --parallel "${TF_DSV41_SLOTS:-1}" --context "${TF_DSV41_CONTEXT:-4096}"
           --name DeepSeek-V4.1-Flash-TF --max-tokens 32768)
    [[ "${TF_DSV41_THINKING:-1}" != 0 ]] || args+=(--no-thinking)
    [[ -z "${TF_DSV41_DEFAULT_EFFORT:-}" ]] || args+=(--reasoning-effort "$TF_DSV41_DEFAULT_EFFORT")
    [[ "$serving" != 1 || -z "${NATIVE_AUTH_FILE:-}" ]] || args+=(--api-key-file /run/tensorfold/auth-keys)
else
    args+=(tf-dsv41 follow /model /assets)
fi
if [[ "$mode" == --dry-run ]]; then
    safe_quote_argv "${args[@]}" || exit $?
    exit
fi
if [[ "$mode" == --effective-profile ]]; then
    # Names and the container's values; credential names appear by name only.
    compgen -v | safe_command python3 scripts/engine_settings.py profile "${args[@]}"
    exit
fi
image_rev=$(safe_capture revision docker image inspect -f '{{index .Config.Labels "org.tensorfold.revision"}}' "$IMAGE")
[[ "$image_rev" == "$rev" ]] || { echo "image engine revision differs from config/tensorfold.rev" >&2; exit 2; }
if [[ -n "$tree" ]]; then
    image_tree=$(safe_capture revision docker image inspect -f '{{index .Config.Labels "org.tensorfold.tree"}}' "$IMAGE")
    [[ "$image_tree" == "$tree" ]] || { echo "image engine tree differs from config/tensorfold.tree; rebuild the image" >&2; exit 2; }
fi
# The image's runtime config, platform and ordered layer digests, hashed inside the control so no image setting value
# is printed. Not its .Id: that is the manifest digest under Docker's containerd image store and the config digest
# under overlay2, so the same loaded image has two IDs on a mixed pair.
image_id=$(safe_capture image_identity docker image inspect -f '{"config":{{json .Config}},"layers":{{json .RootFS.Layers}},"os":{{json .Os}},"architecture":{{json .Architecture}},"variant":{{json .Variant}}}' "$IMAGE")
if [[ "$mode" == --check-aot ]]; then
    [[ -f "$ASSETS_DIR/sigs.json" ]] || { echo 'missing assets/sigs.json; see docs/ZIG-SERVE.md' >&2; exit 2; }
    safe_command mkdir -p "$STATE_DIR"
    # No GPU device is exposed for host-only enumeration.
    safe_command docker run --rm --init --runtime=runc -e NVIDIA_VISIBLE_DEVICES=void \
        -v "$ASSETS_DIR:/assets:ro" -v "$STATE_DIR:/state" "${envs[@]}" \
        -e "TF_TP_WORLD=$world" -e "TF_TP_RANK=$rank" -e "TF_TP_DEVICE=$tp_device" \
        -e "TF_TP_MASTER=$TF_TP_MASTER" -e "TF_TP_PORT=${TF_TP_PORT:-29571}" \
        -e "TF_COMM_BACKEND=$comm_backend" \
        -e TF_DSV41_ASSETS=/assets -e TF_DSV41_ENGRAM_DIR=/engram \
        -e TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin \
        "$IMAGE" tf-dsv41 aot-needs /assets/sigs.json "/state/aot-needs-r$rank.json"
    safe_command python3 scripts/check_native_assets.py --needs "$STATE_DIR/aot-needs-r$rank.json" --aot "$ASSETS_DIR/aot"
    exit $?
fi
for key in MODEL_DIR ENGRAM_DIR ASSETS_DIR CACHE_DIR; do
    [[ -d "${!key}" ]] || { echo "required native directory missing: $key" >&2; exit 2; }
done
export TF_TP_WORLD=$world
identity=$(safe_capture json python3 scripts/check_native_assets.py --rank "$rank" --world "$world" --model "$MODEL_DIR" \
    --engram "$ENGRAM_DIR" --assets "$ASSETS_DIR" --context "${TF_DSV41_CONTEXT:-4096}" \
    --revision "$rev" --image-id "$image_id")
if [[ "$mode" == --identity ]]; then printf '%s\n' "$identity"; exit; fi
stop_file=${STOP_FILE:-$STATE_DIR/native-ops/STOP}
[[ ! -e "$stop_file" ]] || { echo 'durable STOP is set; use serve.sh start explicitly' >&2; exit 78; }
if [[ "$mode" == --detach ]]; then args=(docker run --detach "${args[@]:2}"); fi
if [[ -n "${GUARD_CONFIG:-}" ]]; then
    safe_command python3 scripts/guard/lifecycle.py --config "$GUARD_CONFIG" check --operation start
fi
# PREFLIGHT=1 opts into the read-only local Engram/memory checks from #61.
if [[ "${PREFLIGHT:-0}" == 1 ]]; then
    rc=0
    read -r -a pf_args <<< "${PREFLIGHT_ARGS:-}"
    safe_command python3 scripts/preflight.py --config "$config" --rank "$rank" --world "$world" "${pf_args[@]}" || rc=$?
    if (( rc >= 2 )); then echo "rank $rank: preflight failed (exit $rc)" >&2; exit 2; fi
fi
if [[ "$comm_backend" == roce && "${TF_TP_ROCE_WIRE:-verbs}" != shm && ! -d /dev/infiniband ]]; then
    echo 'TF_COMM_BACKEND=roce requires /dev/infiniband; set TF_COMM_BACKEND=nccl or mailbox on hosts without InfiniBand' >&2
    exit 2
fi
safe_command mkdir -p "$PREPARED_DIR" "$STATE_DIR/sessions"
safe_command "${args[@]}"

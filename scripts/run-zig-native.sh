#!/usr/bin/env bash
# Run one native rank directly on the host (rootless / without Docker), reusing CONFIG.
# Maps Docker container mount paths (/model, /engram, /assets, /prepared, /sessions, /state, /cache)
# to the host directory variables from CONFIG, forwards all pinned engine settings (including
# TF_DSV41_ENGRAM_CACHE), and defaults TF_EXPERIMENTAL=deepseek and NCCL_CUMEM*_ENABLE=0.
{ set +x; } 2>/dev/null
safe_dir=${BASH_SOURCE[0]%/*}
[[ "$safe_dir" != "${BASH_SOURCE[0]}" ]] || safe_dir=.
source "$safe_dir/safe_shell.sh"
export CONFIG=${CONFIG:-config/prod-zig.env}
[[ "$CONFIG" == /* ]] || CONFIG="${safe_exec%/*}/../$CONFIG"
[[ -z "${TENSORFOLD_API_KEY:-}" ]] || export TF_NATIVE_REQUIRE_FILE=1
safe_main "${BASH_SOURCE[0]}" "$@"
set -euo pipefail
cd "${safe_exec%/*}/.."

rank=${1:?usage: run-zig-native.sh RANK [--dry-run|--effective-profile|--identity|--check-aot]}
[[ "$rank" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'rank must be a non-negative integer' >&2; exit 2; }
mode=${2:-}
case "$mode" in ''|--dry-run|--effective-profile|--identity|--check-aot) ;; *) echo 'unknown launch option' >&2; exit 2 ;; esac
config=${CONFIG:-config/prod-zig.env}
[[ -f "$config" ]] || { echo 'configuration missing; copy a native profile to CONFIG' >&2; exit 2; }

caller_tp_device=${TF_TP_DEVICE:-}
caller_prefix=${NATIVE_PREFIX:-}
set -a
source "$config" >/dev/null 2>&1
{ set +x; } 2>/dev/null
set +a
safe_credentials || exit $?

native_prefix=${caller_prefix:-${NATIVE_PREFIX:-/opt/tensorfold}}
if [[ "$native_prefix" != /* || "$native_prefix" == *:* || "$native_prefix" == *$'\n'* || "$native_prefix" == *$'\r'* ]]; then
    echo 'NATIVE_PREFIX must be an absolute path without colons or newlines' >&2
    exit 2
fi
if [[ "$native_prefix" != / ]]; then
    native_prefix=${native_prefix%/}
fi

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
    cuda_visible=
elif [[ "$gpu_devices" =~ ^[0-9]+(,[0-9]+)*$ || "$gpu_devices" =~ ^(GPU|MIG)-[0-9a-fA-F-]+(,(GPU|MIG)-[0-9a-fA-F-]+)*$ ]]; then
    cuda_visible=$gpu_devices
    IFS=',' read -r -a gpu_list <<< "$gpu_devices"
    if (( tp_device >= ${#gpu_list[@]} )); then
        echo "TF_TP_DEVICE=$tp_device is out of range for GPU_DEVICES=$gpu_devices (visible devices 0..$((${#gpu_list[@]} - 1)))" >&2
        exit 2
    fi
else
    echo 'GPU_DEVICES must be all, a comma-separated list of GPU indices, or GPU/MIG UUIDs' >&2
    exit 2
fi

[[ -z "${CUDA_SM:-}" || "$CUDA_SM" =~ ^[0-9]+$ ]] || { echo 'CUDA_SM must be numeric (e.g. 90, 120, 121)' >&2; exit 2; }
if [[ -n "${CPUSET_CPUS:-}" ]] && ! [[ "$CPUSET_CPUS" =~ ^[0-9]+([-,][0-9]+)*$ ]]; then
    echo 'CPUSET_CPUS must be a comma/hyphen CPU list (e.g. 0-15,32-47)' >&2; exit 2
fi

serving=0
if [[ "$rank" == 0 && "$mode" != --check-aot && "$mode" != --identity ]]; then serving=1; fi
if [[ "$serving" == 1 && ( -n "${TENSORFOLD_API_KEY:-}" || "${TF_NATIVE_REQUIRE_FILE:-0}" == 1 ) && -z "${NATIVE_AUTH_FILE:-}" ]]; then
    echo 'native authentication requires NATIVE_AUTH_FILE; move TENSORFOLD_API_KEY out of CONFIG into an owned mode-0600 file' >&2
    exit 2
fi

required_keys=(MODEL_DIR ENGRAM_DIR ASSETS_DIR STATE_DIR CACHE_DIR)
if [[ -n "${TF_DSV41_PREPARED:-}" ]]; then
    required_keys+=(PREPARED_DIR)
fi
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
if [[ -n "${PREPARED_DIR:-}" && "$PREPARED_DIR" == *'<'* ]]; then
    PREPARED_DIR=
fi

map_host_path() {
    local val=$1 var=${2:-}
    case "$val" in
        /model|/model/*) printf '%s%s' "$MODEL_DIR" "${val#/model}" ;;
        /engram|/engram/*) printf '%s%s' "$ENGRAM_DIR" "${val#/engram}" ;;
        /assets|/assets/*) printf '%s%s' "$ASSETS_DIR" "${val#/assets}" ;;
        /prepared|/prepared/*)
            if [[ -z "${PREPARED_DIR:-}" ]]; then
                echo "set required native setting PREPARED_DIR when ${var:-a path setting} uses /prepared" >&2
                return 2
            fi
            printf '%s%s' "$PREPARED_DIR" "${val#/prepared}"
            ;;
        /sessions|/sessions/*) printf '%s%s' "$STATE_DIR/sessions" "${val#/sessions}" ;;
        /state|/state/*) printf '%s%s' "$STATE_DIR" "${val#/state}" ;;
        /cache|/cache/*) printf '%s%s' "$CACHE_DIR" "${val#/cache}" ;;
        *) printf '%s' "$val" ;;
    esac
}

for path_var in TF_DSV41_PREPARED TF_DSV41_SESSION_DISK TENSORFOLD_REQUEST_LOG TF_DSV41_PF_DENSE_TABLE TF_DSV41_CALIB_DIR TF_DSV41_PROFILE TF_DSV41_PHASES_OUT; do
    if [[ -n "${!path_var:-}" ]]; then
        mapped=$(map_host_path "${!path_var}" "$path_var") || exit 2
        printf -v "$path_var" '%s' "$mapped"
        export "$path_var"
    fi
done

host_arch=$(safe_capture names uname -m)
is_gb10=0
if [[ ( "$host_arch" == aarch64 || "$host_arch" == arm64 ) && "${CUDA_SM:-121}" == 121 ]]; then
    is_gb10=1
fi
rev=$(safe_capture revision cat config/tensorfold.rev)

export TF_EXPERIMENTAL=deepseek
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export NCCL_CUMEM_HOST_ENABLE=${NCCL_CUMEM_HOST_ENABLE:-0}

forward_names=$(compgen -v | safe_capture names python3 scripts/engine_settings.py forward) || exit 2
values=()
unset_args=()
env_pairs=()
profile_envs=()

while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    values+=("${!key}")
    if [[ "$comm_backend" != roce ]]; then
        case "$key" in
            TF_TP_ROCE_*|TF_ROCE|TF_ROCE_*|NCCL_IB_HCA)
                unset_args+=(-u "$key")
                unset "$key"
                continue
                ;;
        esac
    fi
    export "$key"
    env_pairs+=("$key=${!key}")
    profile_envs+=(-e "$key")
done <<< "$forward_names"

if [[ -n "${TF_CUDA_HOST_WFE:-}" ]]; then
    values+=("$TF_CUDA_HOST_WFE")
    if [[ "$host_arch" == aarch64 || "$host_arch" == arm64 ]]; then
        export TF_CUDA_HOST_WFE
        env_pairs+=("TF_CUDA_HOST_WFE=$TF_CUDA_HOST_WFE")
        profile_envs+=(-e TF_CUDA_HOST_WFE)
    else
        unset_args+=(-u TF_CUDA_HOST_WFE)
        if [[ "$TF_CUDA_HOST_WFE" != 0 ]]; then
            echo "note: omitting TF_CUDA_HOST_WFE on $host_arch (aarch64 only)" >&2
        fi
        unset TF_CUDA_HOST_WFE
    fi
fi

if [[ -n "${TF_DSV41_L2PF_PACE_GBPS:-}" ]]; then
    values+=("$TF_DSV41_L2PF_PACE_GBPS")
    if [[ "$is_gb10" == 1 || "$TF_DSV41_L2PF_PACE_GBPS" != 150 ]]; then
        export TF_DSV41_L2PF_PACE_GBPS
        env_pairs+=("TF_DSV41_L2PF_PACE_GBPS=$TF_DSV41_L2PF_PACE_GBPS")
        profile_envs+=(-e TF_DSV41_L2PF_PACE_GBPS)
    else
        unset_args+=(-u TF_DSV41_L2PF_PACE_GBPS)
        echo "note: omitting GB10 TF_DSV41_L2PF_PACE_GBPS=150 on non-SM-121 host ($host_arch, CUDA_SM=${CUDA_SM:-unset})" >&2
        unset TF_DSV41_L2PF_PACE_GBPS
    fi
fi

if [[ "$is_gb10" == 0 && "${TF_DSV41_L2PF:-0}" == 1 && ( -z "${TF_DSV41_L2PF_PACE_GBPS:-}" || "${TF_DSV41_L2PF_PACE_GBPS:-}" == 150 ) ]]; then
    echo 'warning: TF_DSV41_L2PF=1 uses the engine default 150 GB/s pacing kernel; set TF_DSV41_L2PF=0 on discrete RTX GPUs to disable it' >&2
fi

[[ ${#values[@]} == 0 ]] || safe_check_argv "${values[@]}" || exit 2
case "${TF_DSV41_DEFAULT_EFFORT:-}" in ''|low|medium|high|xhigh) ;;
    *) echo 'TF_DSV41_DEFAULT_EFFORT must be low, medium, high or xhigh' >&2; exit 2 ;; esac

kernel_image="$native_prefix/share/tp_mailbox.fatbin"
ld_path="$native_prefix/lib"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    case ":$LD_LIBRARY_PATH:" in
        ":$native_prefix/lib:"*) ld_path=$LD_LIBRARY_PATH ;;
        *) ld_path="$native_prefix/lib:$LD_LIBRARY_PATH" ;;
    esac
fi

export TF_TP_WORLD=$world
export TF_TP_RANK=$rank
export TF_TP_DEVICE=$tp_device
export TF_TP_MASTER=$TF_TP_MASTER
export TF_TP_PORT=${TF_TP_PORT:-29571}
export TF_COMM_BACKEND=$comm_backend
export TF_DSV41_ASSETS=$ASSETS_DIR
export TF_DSV41_ENGRAM_DIR=$ENGRAM_DIR
export TF_TP_KERNEL_IMAGE=$kernel_image

launcher_pairs=(
    "LD_LIBRARY_PATH=$ld_path"
    "TF_TP_WORLD=$world"
    "TF_TP_RANK=$rank"
    "TF_TP_DEVICE=$tp_device"
    "TF_TP_MASTER=$TF_TP_MASTER"
    "TF_TP_PORT=$TF_TP_PORT"
    "TF_COMM_BACKEND=$comm_backend"
    "TF_DSV41_ASSETS=$ASSETS_DIR"
    "TF_DSV41_ENGRAM_DIR=$ENGRAM_DIR"
    "TF_TP_KERNEL_IMAGE=$kernel_image"
)
profile_envs+=(
    -e "TF_TP_WORLD=$world" -e "TF_TP_RANK=$rank" -e "TF_TP_DEVICE=$tp_device"
    -e "TF_TP_MASTER=$TF_TP_MASTER" -e "TF_TP_PORT=$TF_TP_PORT"
    -e "TF_COMM_BACKEND=$comm_backend"
    -e "TF_DSV41_ASSETS=$ASSETS_DIR" -e "TF_DSV41_ENGRAM_DIR=$ENGRAM_DIR"
    -e "TF_TP_KERNEL_IMAGE=$kernel_image"
)
if [[ -n "$cuda_visible" ]]; then
    launcher_pairs+=("CUDA_VISIBLE_DEVICES=$cuda_visible")
    profile_envs+=(-e "CUDA_VISIBLE_DEVICES=$cuda_visible")
elif [[ -n "${GPU_DEVICES:-}" && "$GPU_DEVICES" == all ]]; then
    unset_args+=(-u CUDA_VISIBLE_DEVICES)
fi

check_secret_file() {
    local var=$1 path=$2 example=$3
    safe_command python3 -c '
import os, stat, sys
var, path, example = sys.argv[1:4]
shared = [os.path.realpath(d) for d in sys.argv[4:] if d]
try:
    if (not os.path.isabs(path) or any(c in path for c in ":\r\n")
            or os.path.realpath(path) != os.path.normpath(path)):
        raise ValueError
    info = os.lstat(path)
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid not in (os.geteuid(), 0) or not os.access(path, os.R_OK)
            or not 0 < info.st_size <= 1048576):
        raise ValueError
    if any(os.path.commonpath([path, d]) == d for d in shared):
        raise ValueError
except (OSError, ValueError):
    raise SystemExit(f"{var} must be a readable nonempty regular file with mode 0600, owned by you (or root when running as root), at an absolute symlink-free path outside the checkout and the model, engram, assets, prepared, state and cache directories")
sys.path.insert(0, "scripts")
from redact import redact_argv
if redact_argv([f"{var}={path}"]) != [f"{var}={path}"]:
    raise SystemExit(f"{var} has a file name that reads as a credential label; rename the file, for example to {example}")
' "$var" "$path" "$example" "$PWD" "$MODEL_DIR" "$ENGRAM_DIR" "$ASSETS_DIR" "${PREPARED_DIR:-}" "$STATE_DIR" "$CACHE_DIR" || exit 2
}

if [[ "$serving" == 1 && -n "${NATIVE_AUTH_FILE:-}" ]]; then
    check_secret_file NATIVE_AUTH_FILE "$NATIVE_AUTH_FILE" keys
fi
if [[ "$mode" != --check-aot && "$mode" != --identity && -n "${TF_RANK_SECRET_FILE:-}" ]]; then
    check_secret_file TF_RANK_SECRET_FILE "$TF_RANK_SECRET_FILE" rank-group
    launcher_pairs+=("TF_RANK_SECRET_FILE=$TF_RANK_SECRET_FILE")
    profile_envs+=(-e "TF_RANK_SECRET_FILE=$TF_RANK_SECRET_FILE")
fi

cmd=()
if [[ -n "${CPUSET_CPUS:-}" ]]; then
    cmd+=(taskset -c "$CPUSET_CPUS")
fi
if [[ "$rank" == 0 ]]; then
    cmd+=("$native_prefix/bin/tensorfold-dsv41" serve "$MODEL_DIR" --host "${HOST:-localhost}" --port "${PORT:-8000}"
          --parallel "${TF_DSV41_SLOTS:-1}" --context "${TF_DSV41_CONTEXT:-4096}"
          --name DeepSeek-V4.1-Flash-TF --max-tokens 32768)
    [[ "${TF_DSV41_THINKING:-1}" != 0 ]] || cmd+=(--no-thinking)
    [[ -z "${TF_DSV41_DEFAULT_EFFORT:-}" ]] || cmd+=(--reasoning-effort "$TF_DSV41_DEFAULT_EFFORT")
    [[ "$serving" != 1 || -z "${NATIVE_AUTH_FILE:-}" ]] || cmd+=(--api-key-file "$NATIVE_AUTH_FILE")
else
    cmd+=("$native_prefix/bin/tf-dsv41" follow "$MODEL_DIR" "$ASSETS_DIR")
fi

args=(env ${unset_args[@]+"${unset_args[@]}"} "${env_pairs[@]}" "${launcher_pairs[@]}" "${cmd[@]}")

if [[ "$mode" == --dry-run ]]; then
    safe_quote_argv "${args[@]}" || exit $?
    exit 0
fi
if [[ "$mode" == --effective-profile ]]; then
    compgen -v | safe_command python3 scripts/engine_settings.py profile "${profile_envs[@]}"
    exit 0
fi

for req_bin in "$native_prefix/bin/tensorfold-dsv41" "$native_prefix/bin/tf-dsv41"; do
    [[ -x "$req_bin" ]] || { echo "missing native executable: $req_bin (set NATIVE_PREFIX)" >&2; exit 2; }
done
[[ -f "$kernel_image" ]] || { echo "missing native kernel image: $kernel_image (set NATIVE_PREFIX)" >&2; exit 2; }

if [[ "$mode" == --check-aot ]]; then
    [[ -f "$ASSETS_DIR/sigs.json" ]] || { echo 'missing assets/sigs.json; see docs/ZIG-SERVE.md' >&2; exit 2; }
    safe_command mkdir -p "$STATE_DIR"
    safe_command env ${unset_args[@]+"${unset_args[@]}"} "${env_pairs[@]}" "${launcher_pairs[@]}" \
        CUDA_VISIBLE_DEVICES= "$native_prefix/bin/tf-dsv41" aot-needs "$ASSETS_DIR/sigs.json" "$STATE_DIR/aot-needs-r$rank.json"
    safe_command python3 scripts/check_native_assets.py --needs "$STATE_DIR/aot-needs-r$rank.json" --aot "$ASSETS_DIR/aot"
    exit $?
fi

for key in MODEL_DIR ENGRAM_DIR ASSETS_DIR CACHE_DIR; do
    [[ -d "${!key}" ]] || { echo "required native directory missing: $key" >&2; exit 2; }
done

native_id=$(safe_capture image_id python3 -c '
import hashlib, json, sys
h = hashlib.sha256()
payload = {"arch": sys.argv[1], "files": {}}
for p in sys.argv[2:]:
    with open(p, "rb") as f:
        payload["files"][p.rsplit("/", 1)[-1]] = hashlib.file_digest(f, "sha256").hexdigest()
h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
print("sha256:" + h.hexdigest())
' "$host_arch" "$native_prefix/bin/tensorfold-dsv41" "$native_prefix/bin/tf-dsv41" "$kernel_image")

identity=$(safe_capture json python3 scripts/check_native_assets.py --rank "$rank" --world "$world" --model "$MODEL_DIR" \
    --engram "$ENGRAM_DIR" --assets "$ASSETS_DIR" --context "${TF_DSV41_CONTEXT:-4096}" \
    --revision "$rev" --image-id "$native_id")
if [[ "$mode" == --identity ]]; then printf '%s\n' "$identity"; exit 0; fi

stop_file=${STOP_FILE:-$STATE_DIR/native-ops/STOP}
[[ ! -e "$stop_file" ]] || { echo 'durable STOP is set; remove STOP or start explicitly' >&2; exit 78; }
if [[ -n "${GUARD_CONFIG:-}" ]]; then
    safe_command python3 scripts/guard/lifecycle.py --config "$GUARD_CONFIG" check --operation start
fi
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
mkdir_targets=("$STATE_DIR/sessions")
[[ -z "${PREPARED_DIR:-}" ]] || mkdir_targets+=("$PREPARED_DIR")
for out_var in TENSORFOLD_REQUEST_LOG TF_DSV41_PROFILE TF_DSV41_PHASES_OUT; do
    if [[ -n "${!out_var:-}" && "${!out_var}" == */* ]]; then
        mkdir_targets+=("${!out_var%/*}")
    fi
done
safe_command mkdir -p "${mkdir_targets[@]}"
safe_command "${args[@]}"

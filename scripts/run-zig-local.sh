#!/usr/bin/env bash
# Launch or manage all TP=X native ranks on a single host with one shared CONFIG.
# Exposes GPU_DEVICES (or CUDA_VISIBLE_DEVICES, default all) to each container and binds rank r to logical TF_TP_DEVICE=r.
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
mode=${1:-}
case "$mode" in
    ''|up|--detach|start|stop|--stop|--dry-run|--effective-profile|--identity|--check-aot) ;;
    *) echo 'usage: run-zig-local.sh [up|--detach|stop|--dry-run|--effective-profile|--identity|--check-aot]' >&2; exit 2 ;;
esac
config=${CONFIG:-config/prod-zig.env}
[[ -f "$config" ]] || { echo 'configuration missing; copy a native profile to CONFIG' >&2; exit 2; }
set -a
source "$config" >/dev/null 2>&1
{ set +x; } 2>/dev/null
set +a
safe_credentials || exit $?
[[ -z "${TENSORFOLD_API_KEY:-}" ]] || export TF_NATIVE_REQUIRE_FILE=1
world=${TF_TP_WORLD:-2}
if ! [[ "$world" =~ ^[1-9][0-9]*$ ]] || (( world < 1 || world > 64 )); then
    echo 'TF_TP_WORLD must be an integer in 1..64' >&2; exit 2
fi
prefix=${CONTAINER_PREFIX:-tensorfold-zig}
[[ "$prefix" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'invalid CONTAINER_PREFIX' >&2; exit 2; }
gpu_devices=${GPU_DEVICES:-${CUDA_VISIBLE_DEVICES:-all}}
if [[ "$gpu_devices" != all ]]; then
    IFS=',' read -r -a gpu_list <<< "$gpu_devices"
    if (( ${#gpu_list[@]} < world )); then
        echo "GPU_DEVICES=$gpu_devices lists ${#gpu_list[@]} device(s), need at least TF_TP_WORLD=$world" >&2
        exit 2
    fi
fi
export GPU_DEVICES="$gpu_devices"
export TF_TP_WORLD="$world"
if (( world == 1 )) && [[ -z "${TF_TP_MASTER:-}" ]]; then
    export TF_TP_MASTER=127.0.0.1
fi

stop_ranks() {
    local timeout=${STOP_TIMEOUT:-80}
    [[ "$timeout" =~ ^[0-9]+$ ]] || timeout=80
    local r
    for (( r = 0; r < world; r++ )); do
        safe_command docker stop -t "$timeout" "$prefix-r$r" >/dev/null 2>&1 || true
    done
}

case "$mode" in
    stop|--stop)
        stop_ranks
        exit 0
        ;;
    --dry-run|--effective-profile|--check-aot)
        for (( r = 0; r < world; r++ )); do
            echo "=== rank $r / $world ==="
            TF_TP_DEVICE="$r" safe_command bash scripts/run-zig.sh "$r" "$mode"
        done
        exit 0
        ;;
    --identity)
        first=
        for (( r = 0; r < world; r++ )); do
            got=$(TF_TP_DEVICE="$r" safe_capture json bash scripts/run-zig.sh "$r" --identity)
            echo "rank $r: $got"
            if [[ -z "$first" ]]; then
                first=$got
            elif [[ "$got" != "$first" ]]; then
                echo "rank $r identity differs from rank 0" >&2
                exit 2
            fi
        done
        exit 0
        ;;
esac

if [[ "$mode" == --detach || "$mode" == start ]]; then
    for (( r = world - 1; r >= 1; r-- )); do
        TF_TP_DEVICE="$r" safe_command bash scripts/run-zig.sh "$r" --detach
    done
    TF_TP_DEVICE=0 safe_command bash scripts/run-zig.sh 0 --detach
    exit 0
fi

started=()
trap 'for r in ${started[@]+"${started[@]}"}; do safe_command docker stop -t 15 "$prefix-r$r" >/dev/null 2>&1 || true; done' EXIT
for (( r = world - 1; r >= 1; r-- )); do
    TF_TP_DEVICE="$r" safe_command bash scripts/run-zig.sh "$r" --detach
    started+=("$r")
done
TF_TP_DEVICE=0 safe_command bash scripts/run-zig.sh 0

#!/usr/bin/env bash
# Generic RTX TP=X profiling and env matrix (arms A0..A8, B1..B6, C1..C2, M4; default A0..A5).
#
# Runs each arm with:
#   - calib-zig-*.json snapshot before the run (and optional backup/clear between arms)
#   - nvidia-smi dmon + iostat -xz telemetry (when available)
#   - TF_DSV41_BOOT_TRACE=1, TF_DSV41_WIN_PROF=1, TF_DSV41_PHASES=1 (u8, not "sync"),
#     per-rank TF_DSV41_PHASES_OUT, and rank-0-only TF_DSV41_PROFILE on arm A5 (GRAPHS=0)
#   - unset TF_DSV41_SESSION_DISK by default for quick A/B boots (set KEEP_SESSION_DISK=1 to keep)
#   - bench/speed.py (prefill,decode,multi) + --compare summary across completed arms
#
# Usage:
#   bench/rtx-matrix.sh [--dry-run] [--list] [--env ARM] [--help] [ARM...]
#
# Arms (default: A0 A1 A2 A3 A4 A5):
#   A0  Clean baseline (4K, FP16/BF16, 4M Engram cache, 1 MiB mailbox, calib_stat=min)
#   A1  A0 + prefill FP8/TC (PF_DENSE_FP8=1, RG_TC=1, GM_FP8=1)
#   A2  A1 + 8K prefill + Engram dedup + ENGRAM_CACHE (default 33554432)
#   A3  A2 + BRANCHES=1 + 16 MiB mailbox + LL mailbox (default 0; set LL_KB=128 to bisect) + PF_OVERLAP
#   A4  A3 + LIN2_CLUSTER=1 (+ X3LD_EPI, default 0; set X3LD_EPI=1 to bisect)
#   A5  A0 + GRAPHS=0 + rank-0 TF_DSV41_PROFILE (eager per-kernel GPU waterfall; run without nsys first)
#   A6  Clean 4K + FP8/TC + Engram dedup/cache + promoted Wave 6 defaults (A6-best; LL_KB=0, X3LD_EPI=0)
#   A7  A6 + Wave 7 opt-ins (GM_FP8_V2=1, MHC_PF_FUSED=1, MHC_PF_SPLIT=1 on TP=2 with PF_OVERLAP=0, PF_KEEP_WS)
#   A8  A7 + Wave 8A opt-in (ROUTER_SK=1; WK=4 intra-CTA split-K router GEMV for R <= 64)
#   B1  A7 with LIN2_CLUSTER=0 (Wave 8B default-ON reference: x3ld grouped grid + SM-aware dspark_emit)
#   B2  B1 + X3LD_GU_SK (default 8; set X3LD_GU_SK=10 to sweep non-fused gate/up split-K)
#   B3  B1 + X3LD_DOWN_SK (default 3, keeps PD=2 on TP=2; set X3LD_DOWN_SK=2 to sweep down split-K)
#   B4  B1 + DENSE_NON_POW2_SK (default 1) + DENSE_MIN_TILES (default 0; set 4 for B4b/B4c sweeps)
#   B5  B1 + LIN2_CLUSTER=1 (+ DENSE_NON_POW2_SK=1 when B5_NON_POW2_SK=1; clean LIN2_CLUSTER A/B, X3LD_EPI=0)
#   B6  A7 + combined Wave 8A/8B (ROUTER_SK, X3LD_GU_SK, DENSE_NON_POW2_SK, DENSE_MIN_TILES, optional B6_DOWN_SK)
#   C1  A7 + Wave 8C opt-in (ATTN_PF_CUDA=1; native CUDA BF16 CSA2/SWA prefill attention)
#   C2  A7 + PREFETCH_AHEAD=1 (+ ATTN_PF_CUDA=1 when C2_ATTN_PF_CUDA=1; overlaps cross-segment Engram I/O)
#   M4  A7 + ATTN_PF_CUDA=1 + DENSE3_MINB4=1 (Wave 9 opt-in: native CUDA prefill attn + M<=8 dense3 WK=4 4-CTA/SM)
# Note: TF_DSV41_PF_DENSE_TABLE is unset on every arm so Wave 6B's SM-aware heuristic runs on sm_120.
# Note: TF_DSV41_STREAM_RB=4 is the default in config/prod-zig-rtx-pro6000-tp2.env.example; run --check-aot to compile _stream_rb4.
#
# Environment variables:
#   CONFIG             Base env file for docker/native runners (default: config/prod-zig.env)
#   RUNNER             native | docker | external (default: native if NATIVE_PREFIX is set, else docker)
#   NATIVE_PREFIX      Install prefix for RUNNER=native (passed to scripts/run-zig-native.sh)
#   URL                Server base URL (default: http://127.0.0.1:8000)
#   OUT_DIR            Output directory (default: /tmp/rtx-matrix-YYYYmmdd-HHMMSS)
#   CACHE_DIR          Host cache directory to inspect for calib-zig-*.json (default: from CONFIG)
#   STATE_DIR          Host state directory (default: from CONFIG)
#   CALIB_DIR          Explicit host calibration directory to inspect/clear (default: from CONFIG)
#   GPUS               GPU list for nvidia-smi dmon and GPU_DEVICES (default: 0,1)
#   WORLD              TP world size override (default: TF_TP_WORLD from CONFIG, else 2)
#   SUITE              speed.py --suite (default: prefill,decode,multi)
#   LENGTHS            speed.py --lengths (default: 8192,32768)
#   TOKENS             speed.py --tokens (default: 128)
#   PROMPTS            speed.py --prompts (default: mia,code)
#   STREAMS            speed.py --streams (default: 2,4)
#   REPS               speed.py --reps (default: 1)
#   EXTRA_SPEED_ARGS   Optional whitespace-separated extra flags for speed.py
#   ENGRAM_CACHE       TF_DSV41_ENGRAM_CACHE for A2..A4 (default: 33554432; use 4194304 on <128 GiB RAM)
#   LL_KB              TF_TP_MAILBOX_LL_KB for A3..A4 (default: 0; 128 regressed multi-stream ~15-20% on PCIe NODE)
#   X3LD_EPI           TF_DSV41_X3LD_EPI for A4 (default: 0; 1 regressed calib v16 and prefill on sm_120)
#   PF_OVERLAP         TF_DSV41_PF_OVERLAP for A3..A4 and A6 on TP=2 (default: 4; A7+ forces 0 for MHC_PF_SPLIT)
#   PF_KEEP_WS         TF_DSV41_PF_KEEP_WS for A7+ (default: 0; set 1 to A/B retained workspace, see ds-perf #106)
#   ROUTER_SK          TF_DSV41_ROUTER_SK for B6 (default: 1; A8 always forces 1)
#   X3LD_GU_SK         TF_DSV41_X3LD_GU_SK for B2/B6 (default: 8; 0..32, 0=4)
#   X3LD_DOWN_SK       TF_DSV41_X3LD_DOWN_SK for B3 (default: 3; 1..32, unset on other arms)
#   DENSE_NON_POW2_SK  TF_DSV41_DENSE_NON_POW2_SK for B4/B6 (default: 1; ignored on sms <= 48)
#   DENSE_MIN_TILES    TF_DSV41_DENSE_MIN_TILES for B4/B6 (default: 0; 0..64, 0=8, ignored on sms <= 48)
#   B5_NON_POW2_SK     Set 1 to enable TF_DSV41_DENSE_NON_POW2_SK=1 alongside LIN2_CLUSTER=1 in B5 (default: 0)
#   B6_DOWN_SK         Optional TF_DSV41_X3LD_DOWN_SK for B6 (1..32; unset by default)
#   C2_ATTN_PF_CUDA    Set 1 to enable TF_DSV41_ATTN_PF_CUDA=1 alongside PREFETCH_AHEAD=1 in C2 (default: 0)
#   PREFETCH_AHEAD     TF_DSV41_PREFETCH_AHEAD default for all arms except C2 (default: 1; C2 forces 1)
#   DMON_INTERVAL      Telemetry sampling interval in seconds (default: 1)
#   TELEMETRY          1 to run nvidia-smi dmon + iostat, 0 to skip (default: 1)
#   READY_TIMEOUT      Seconds to wait for /health per arm (default: 1800)
#   STOP_TIMEOUT       Seconds to wait for graceful rank-0 shutdown (default: 80)
#   KEEP_SESSION_DISK  1 to retain TF_DSV41_SESSION_DISK from CONFIG, 0 to unset (default: 0)
#   CLEAR_CALIB        1 to move stale calib-zig-*.json into OUT_DIR before each arm (default: 0)
#   DRY_RUN            1 to print arm commands and env overrides without executing (default: 0)
{ set +x; } 2>/dev/null
safe_exec="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/safe_exec.py"
if [[ "${TF_SAFE_EXEC_PARENT:-}" != "$PPID" ]]; then
    exec python3 "$safe_exec" bash "${BASH_SOURCE[0]}" "$@"
fi
unset TF_SAFE_EXEC_PARENT
set -euo pipefail
umask 077

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONFIG=${CONFIG:-config/prod-zig.env}
[[ "$CONFIG" == /* ]] || CONFIG="$ROOT/$CONFIG"
if [[ -z "${RUNNER:-}" ]]; then
    if [[ -n "${NATIVE_PREFIX:-}" ]]; then
        RUNNER=native
    else
        RUNNER=docker
    fi
fi
URL=${URL:-http://127.0.0.1:8000}
RUN_ID=$(date +%Y%m%d-%H%M%S)
OUT_DIR=${OUT_DIR:-/tmp/rtx-matrix-$RUN_ID}
CACHE_DIR=${CACHE_DIR:-}
STATE_DIR=${STATE_DIR:-}
CALIB_DIR=${CALIB_DIR:-}
GPUS=${GPUS:-0,1}
WORLD=${WORLD:-}
SUITE=${SUITE:-prefill,decode,multi}
LENGTHS=${LENGTHS:-8192,32768}
TOKENS=${TOKENS:-128}
PROMPTS=${PROMPTS:-mia,code}
STREAMS=${STREAMS:-2,4}
REPS=${REPS:-1}
EXTRA_SPEED_ARGS=${EXTRA_SPEED_ARGS:-}
ENGRAM_CACHE=${ENGRAM_CACHE:-33554432}
LL_KB=${LL_KB:-0}
X3LD_EPI=${X3LD_EPI:-0}
PF_OVERLAP=${PF_OVERLAP:-4}
PF_KEEP_WS=${PF_KEEP_WS:-0}
ROUTER_SK=${ROUTER_SK:-1}
X3LD_GU_SK=${X3LD_GU_SK:-8}
X3LD_DOWN_SK=${X3LD_DOWN_SK:-3}
DENSE_NON_POW2_SK=${DENSE_NON_POW2_SK:-1}
DENSE_MIN_TILES=${DENSE_MIN_TILES:-0}
B5_NON_POW2_SK=${B5_NON_POW2_SK:-0}
B6_DOWN_SK=${B6_DOWN_SK:-}
C2_ATTN_PF_CUDA=${C2_ATTN_PF_CUDA:-0}
PREFETCH_AHEAD=${PREFETCH_AHEAD:-1}
DMON_INTERVAL=${DMON_INTERVAL:-1}
TELEMETRY=${TELEMETRY:-1}
READY_TIMEOUT=${READY_TIMEOUT:-1800}
STOP_TIMEOUT=${STOP_TIMEOUT:-80}
KEEP_SESSION_DISK=${KEEP_SESSION_DISK:-0}
CLEAR_CALIB=${CLEAR_CALIB:-0}
DRY_RUN=${DRY_RUN:-0}

die() { echo "rtx-matrix: $*" >&2; exit 2; }
usage() { sed -n '2,75p' "$0" | sed 's/^# \{0,1\}//'; }

redact_stream() {
    python3 -u "$ROOT/scripts/redact.py" text
}

print_env_arm=
list_only=0
arms=()
while (($# > 0)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --list) list_only=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --env)
            (($# >= 2)) || die "--env requires an arm name (A0..A8, B1..B6, C1..C2, M4)"
            print_env_arm=$2
            shift 2
            ;;
        A0|A1|A2|A3|A4|A5|A6|A7|A8|B1|B2|B3|B4|B5|B6|C1|C2|M4) arms+=("$1"); shift ;;
        *) die "unknown argument or arm: $1 (expected A0..A8, B1..B6, C1..C2, M4, or --help)" ;;
    esac
done
if [[ "$list_only" == 1 ]]; then
    sed -n '16,33p' "$0" | sed 's/^# \{0,2\}//'
    exit 0
fi
if ((${#arms[@]} == 0)); then
    arms=(A0 A1 A2 A3 A4 A5)
fi
case "$RUNNER" in
    native|docker|external) ;;
    *) die "RUNNER must be native, docker, or external (got '$RUNNER')" ;;
esac

# Read non-secret topology/path settings from CONFIG in a subshell when available.
cfg_world=
cfg_state=
cfg_cache=
cfg_calib=
cfg_prefix=tensorfold-zig
if [[ -f "$CONFIG" ]]; then
    IFS=$'\t' read -r cfg_world cfg_state cfg_cache cfg_calib cfg_prefix < <(
        bash --norc --noprofile -c '
            set +x
            set -a
            source "$1" >/dev/null 2>&1 || exit 1
            printf "%s\t%s\t%s\t%s\t%s\n" \
                "${TF_TP_WORLD:-}" "${STATE_DIR:-}" "${CACHE_DIR:-}" \
                "${TF_DSV41_CALIB_DIR:-}" "${CONTAINER_PREFIX:-tensorfold-zig}"
        ' _ "$CONFIG"
    ) || true
fi
WORLD=${WORLD:-${cfg_world:-2}}
STATE_DIR=${STATE_DIR:-$cfg_state}
CACHE_DIR=${CACHE_DIR:-$cfg_cache}
CONTAINER_PREFIX=${CONTAINER_PREFIX:-$cfg_prefix}

if ! [[ "$WORLD" =~ ^[1-9][0-9]*$ ]] || ((WORLD > 64)); then
    die "WORLD must be an integer in 1..64 (got '$WORLD')"
fi
if [[ -z "$CALIB_DIR" && -n "$cfg_calib" && -n "$STATE_DIR" ]]; then
    case "$cfg_calib" in
        /state|/state/*) CALIB_DIR="${STATE_DIR}${cfg_calib#/state}" ;;
        /cache|/cache/*) [[ -n "$CACHE_DIR" ]] && CALIB_DIR="${CACHE_DIR}${cfg_calib#/cache}" ;;
        *) CALIB_DIR="$cfg_calib" ;;
    esac
fi

effective_pf_overlap() {
    if ((WORLD != 2)); then
        echo 0
    else
        echo "$PF_OVERLAP"
    fi
}

# Print deduplicated KEY=VALUE assignments for an arm, preserving first-seen key order.
emit_arm_env() {
    local arm=$1
    local ov
    ov=$(effective_pf_overlap)
    local raw=(
        "TF_DSV41_BOOT_TRACE=1"
        "TF_DSV41_WIN_PROF=1"
        "TF_DSV41_PHASES=1"
        "TF_DSV41_CALIB_STAT=min"
        "TF_DSV41_ENGRAM_CACHE=4194304"
        "TF_DSV41_ENGRAM_DEDUP=0"
        "TF_DSV41_PF_DENSE_FP8=0"
        "TF_DSV41_RG_TC=0"
        "TF_DSV41_GM_FP8=0"
        "TF_DSV41_PF_4K=1"
        "TF_DSV41_PF_4K_MEMORY_OK=1"
        "TF_DSV41_PREFILL_CHUNK=4096"
        "TF_DSV41_PREFILL_ROWS=4096"
        "TF_DSV41_PF_8K=0"
        "TF_DSV41_PF_8K_MEMORY_OK=0"
        "TF_DSV41_BRANCHES=0"
        "TF_TP_MAILBOX_MAX_KB=1024"
        "TF_TP_MAILBOX_LL_KB=0"
        "TF_TP_MAILBOX_CE_KB=0"
        "TF_DSV41_PF_OVERLAP=0"
        "TF_DSV41_X3LD_EPI=0"
        "TF_DSV41_LIN2_CLUSTER=0"
        "TF_DSV41_L2PF=0"
        "TF_DSV41_ATTN_SPLIT_ROWS=2"
        "TF_DSV41_ATTN_SPLIT_SWA_ROWS=2"
        "TF_DSV41_ATTN_SPLIT_P2=0"
        "TF_DSV41_ATTN_SWA_DIRECT=0"
        "TF_DSV41_MHC_PROJ_DEFER=0"
        "TF_DSV41_PF_TBO_GM_SMS=0"
        "TF_DSV41_GM_FP8_V2=0"
        "TF_DSV41_MHC_PF_FUSED=0"
        "TF_DSV41_MHC_PF_SPLIT=0"
        "TF_DSV41_PF_KEEP_WS=0"
        "TF_DSV41_ROUTER_SK=0"
        "TF_DSV41_X3LD_GU_SK=0"
        "TF_DSV41_DENSE_NON_POW2_SK=0"
        "TF_DSV41_DENSE_MIN_TILES=0"
        "TF_DSV41_ATTN_PF_CUDA=0"
        "TF_DSV41_PREFETCH_AHEAD=${PREFETCH_AHEAD:-1}"
        "TF_DSV41_DENSE3_MINB4=0"
        "TF_DSV41_GRAPHS=1"
    )
    local set_down_sk=0
    case "$arm" in
        A0) ;;
        A1|A2|A3|A4|A6|A7|A8|B1|B2|B3|B4|B5|B6|C1|C2|M4)
            raw+=(
                "TF_DSV41_PF_DENSE_FP8=1"
                "TF_DSV41_RG_TC=1"
                "TF_DSV41_GM_FP8=1"
            )
            ;;
        A5)
            raw+=("TF_DSV41_GRAPHS=0")
            ;;
        *) die "unknown arm: $arm" ;;
    esac
    case "$arm" in
        A2|A3|A4)
            raw+=(
                "TF_DSV41_PF_4K=0"
                "TF_DSV41_PF_4K_MEMORY_OK=0"
                "TF_DSV41_PF_8K=1"
                "TF_DSV41_PF_8K_MEMORY_OK=1"
                "TF_DSV41_PREFILL_CHUNK=8064"
                "TF_DSV41_PREFILL_ROWS=8064"
                "TF_DSV41_ENGRAM_DEDUP=1"
                "TF_DSV41_ENGRAM_CACHE=$ENGRAM_CACHE"
            )
            ;;
    esac
    case "$arm" in
        A3|A4)
            raw+=(
                "TF_DSV41_BRANCHES=1"
                "TF_TP_MAILBOX_MAX_KB=16384"
                "TF_TP_MAILBOX_LL_KB=$LL_KB"
                "TF_DSV41_PF_OVERLAP=$ov"
            )
            ;;
    esac
    if [[ "$arm" == A4 ]]; then
        raw+=(
            "TF_DSV41_X3LD_EPI=$X3LD_EPI"
            "TF_DSV41_LIN2_CLUSTER=1"
        )
    fi
    case "$arm" in
        A6|A7|A8|B1|B2|B3|B4|B5|B6|C1|C2|M4)
            raw+=(
                "TF_DSV41_ENGRAM_DEDUP=1"
                "TF_DSV41_ENGRAM_CACHE=$ENGRAM_CACHE"
                "TF_DSV41_BRANCHES=1"
                "TF_TP_MAILBOX_MAX_KB=40960"
                "TF_TP_MAILBOX_LL_KB=0"
                "TF_TP_MAILBOX_CE_KB=1024"
                "TF_DSV41_PF_OVERLAP=$ov"
                "TF_DSV41_X3LD_EPI=0"
                "TF_DSV41_LIN2_CLUSTER=1"
                "TF_DSV41_L2PF=1"
                "TF_DSV41_L2PF_MB=64"
                "TF_DSV41_L2PF_PACE_GBPS=1200"
                "TF_DSV41_L2PF_PACE_CTAS=12"
                "TF_DSV41_ATTN_SPLIT_ROWS=8"
                "TF_DSV41_ATTN_SPLIT_SWA_ROWS=8"
                "TF_DSV41_ATTN_SPLIT_P2=1"
                "TF_DSV41_ATTN_SWA_DIRECT=1"
                "TF_DSV41_MHC_PROJ_DEFER=11"
                "TF_DSV41_PF_TBO_GM_SMS=148"
            )
            ;;
    esac
    case "$arm" in
        A7|A8|B1|B2|B3|B4|B5|B6|C1|C2|M4)
            local split=0
            if ((WORLD == 2)); then
                split=1
            fi
            raw+=(
                "TF_DSV41_PF_OVERLAP=0"
                "TF_DSV41_GM_FP8_V2=1"
                "TF_DSV41_MHC_PF_FUSED=1"
                "TF_DSV41_MHC_PF_SPLIT=$split"
                "TF_DSV41_PF_KEEP_WS=$PF_KEEP_WS"
            )
            ;;
    esac
    case "$arm" in
        A8)
            raw+=("TF_DSV41_ROUTER_SK=1")
            ;;
        B1)
            raw+=("TF_DSV41_LIN2_CLUSTER=0")
            ;;
        B2)
            raw+=(
                "TF_DSV41_LIN2_CLUSTER=0"
                "TF_DSV41_X3LD_GU_SK=$X3LD_GU_SK"
            )
            ;;
        B3)
            raw+=(
                "TF_DSV41_LIN2_CLUSTER=0"
                "TF_DSV41_X3LD_DOWN_SK=$X3LD_DOWN_SK"
            )
            set_down_sk=1
            ;;
        B4)
            raw+=(
                "TF_DSV41_LIN2_CLUSTER=0"
                "TF_DSV41_DENSE_NON_POW2_SK=$DENSE_NON_POW2_SK"
                "TF_DSV41_DENSE_MIN_TILES=$DENSE_MIN_TILES"
            )
            ;;
        B5)
            raw+=(
                "TF_DSV41_LIN2_CLUSTER=1"
                "TF_DSV41_DENSE_NON_POW2_SK=$B5_NON_POW2_SK"
            )
            ;;
        B6)
            raw+=(
                "TF_DSV41_LIN2_CLUSTER=1"
                "TF_DSV41_ROUTER_SK=$ROUTER_SK"
                "TF_DSV41_X3LD_GU_SK=$X3LD_GU_SK"
                "TF_DSV41_DENSE_NON_POW2_SK=$DENSE_NON_POW2_SK"
                "TF_DSV41_DENSE_MIN_TILES=$DENSE_MIN_TILES"
            )
            if [[ -n "$B6_DOWN_SK" ]]; then
                raw+=("TF_DSV41_X3LD_DOWN_SK=$B6_DOWN_SK")
                set_down_sk=1
            fi
            ;;
        C1)
            raw+=("TF_DSV41_ATTN_PF_CUDA=1")
            ;;
        C2)
            raw+=(
                "TF_DSV41_PREFETCH_AHEAD=1"
                "TF_DSV41_ATTN_PF_CUDA=$C2_ATTN_PF_CUDA"
            )
            ;;
        M4)
            raw+=(
                "TF_DSV41_ATTN_PF_CUDA=1"
                "TF_DSV41_DENSE3_MINB4=1"
            )
            ;;
    esac
    local -a keys=()
    local -A vals=()
    local entry k v
    for entry in "${raw[@]}"; do
        k=${entry%%=*}
        v=${entry#*=}
        if [[ -z "${vals[$k]+set}" ]]; then
            keys+=("$k")
        fi
        vals[$k]=$v
    done
    for k in "${keys[@]}"; do
        printf '%s=%s\n' "$k" "${vals[$k]}"
    done
    printf 'unset TF_DSV41_PF_DENSE_TABLE\n'
    if [[ "$set_down_sk" != 1 ]]; then
        printf 'unset TF_DSV41_X3LD_DOWN_SK\n'
    fi
    if [[ "$KEEP_SESSION_DISK" != 1 ]]; then
        printf 'unset TF_DSV41_SESSION_DISK\n'
    fi
}

phases_path_for() {
    local arm=$1 rank=$2
    if [[ "$RUNNER" == docker ]]; then
        printf '/state/rtx-matrix-%s/phases-%s-r%s.txt' "$RUN_ID" "$arm" "$rank"
    else
        printf '%s/phases-%s-r%s.txt' "$OUT_DIR" "$arm" "$rank"
    fi
}

profile_path_for() {
    if [[ "$RUNNER" == docker ]]; then
        printf '/state/rtx-matrix-%s/prof-decode-r0.json' "$RUN_ID"
    else
        printf '%s/prof-decode-r0.json' "$OUT_DIR"
    fi
}

if [[ -n "$print_env_arm" ]]; then
    emit_arm_env "$print_env_arm"
    printf 'TF_DSV41_PHASES_OUT=%s\n' "$(phases_path_for "$print_env_arm" 0)"
    if [[ "$print_env_arm" == A5 ]]; then
        printf '# rank 0 only:\nTF_DSV41_PROFILE=%s\n' "$(profile_path_for)"
    fi
    exit 0
fi

extra_args=()
if [[ -n "$EXTRA_SPEED_ARGS" ]]; then
    read -r -a extra_args <<< "$EXTRA_SPEED_ARGS"
fi

if [[ "$DRY_RUN" == 1 ]]; then
    echo "rtx-matrix dry-run: runner=$RUNNER world=$WORLD gpus=$GPUS url=$URL out_dir=$OUT_DIR"
    echo "config=$CONFIG keep_session_disk=$KEEP_SESSION_DISK clear_calib=$CLEAR_CALIB telemetry=$TELEMETRY"
    for arm in "${arms[@]}"; do
        echo "=== $arm ==="
        emit_arm_env "$arm"
        for ((r = 0; r < WORLD; r++)); do
            echo "# rank $r: TF_DSV41_PHASES_OUT=$(phases_path_for "$arm" "$r")"
        done
        if [[ "$arm" == A5 ]]; then
            echo "# rank 0 only: TF_DSV41_PROFILE=$(profile_path_for)"
        fi
        printf 'cmd: %s\n' "$(python3 "$ROOT/scripts/redact.py" argv -- \
            python3 "$ROOT/bench/speed.py" --url "$URL" --suite "$SUITE" --lengths "$LENGTHS" \
            --tokens "$TOKENS" --prompts "$PROMPTS" --streams "$STREAMS" --reps "$REPS" \
            --health --label "$arm" --out "$OUT_DIR/speed-${arm}.json" \
            ${extra_args[@]+"${extra_args[@]}"})"
    done
    exit 0
fi

if [[ "$RUNNER" != external ]]; then
    [[ -f "$CONFIG" ]] || die "CONFIG not found: $CONFIG (set RUNNER=external to benchmark an already-running server)"
fi
if [[ "$RUNNER" == docker && -z "$STATE_DIR" ]]; then
    die "STATE_DIR must be set (in CONFIG or env) when RUNNER=docker"
fi
if [[ "$RUNNER" == external && ${#arms[@]} -gt 1 ]]; then
    die "RUNNER=external runs one arm at a time (pass a single arm, e.g. RUNNER=external bench/rtx-matrix.sh A0)"
fi
if ((WORLD != 2)); then
    echo "rtx-matrix: note: WORLD=$WORLD != 2, so TF_DSV41_PF_OVERLAP is forced to 0 on A3/A4/A6 (and MHC_PF_SPLIT on A7/A8/B1..B6/C1..C2/M4)" >&2
fi

mkdir -p "$OUT_DIR"
scratch=$(mktemp -d)
dmon_pid=
io_pid=
declare -a rank_pids=()

stop_native_ranks() {
    local i pid deadline
    if ((${#rank_pids[@]} == 0)); then
        return 0
    fi
    # Stop rank 0 first for graceful drain.
    pid=${rank_pids[0]:-}
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        deadline=$((SECONDS + STOP_TIMEOUT))
        while kill -0 "$pid" 2>/dev/null && ((SECONDS < deadline)); do
            sleep 1
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
        wait "$pid" 2>/dev/null || true
    fi
    for ((i = 1; i < ${#rank_pids[@]}; i++)); do
        pid=${rank_pids[$i]:-}
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    deadline=$((SECONDS + 15))
    for ((i = 1; i < ${#rank_pids[@]}; i++)); do
        pid=${rank_pids[$i]:-}
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null && ((SECONDS < deadline)); do
            sleep 1
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
        wait "$pid" 2>/dev/null || true
    done
    rank_pids=()
}

stop_docker_ranks() {
    local r
    for ((r = 0; r < WORLD; r++)); do
        docker stop -t "$STOP_TIMEOUT" "${CONTAINER_PREFIX}-r${r}" >/dev/null 2>&1 || true
    done
}

stop_telemetry() {
    if [[ -n "$dmon_pid" ]]; then
        kill "$dmon_pid" 2>/dev/null || true
        wait "$dmon_pid" 2>/dev/null || true
        dmon_pid=
    fi
    if [[ -n "$io_pid" ]]; then
        kill "$io_pid" 2>/dev/null || true
        wait "$io_pid" 2>/dev/null || true
        io_pid=
    fi
}

cleanup() {
    set +e
    stop_telemetry
    if [[ "$RUNNER" == native ]]; then
        stop_native_ranks
    elif [[ "$RUNNER" == docker ]]; then
        stop_docker_ranks
    fi
    if [[ -n "${scratch:-}" && -d "$scratch" ]]; then
        rm -rf "$scratch"
    fi
}
trap cleanup EXIT

dump_calib() {
    local dest="$OUT_DIR/calib-before"
    local log="$OUT_DIR/calib-before.txt"
    local -A seen=()
    local dir f found=0
    : > "$log"
    for dir in "$CALIB_DIR" "$CACHE_DIR" "${STATE_DIR:+$STATE_DIR/calib-zig}"; do
        [[ -n "$dir" && -d "$dir" ]] || continue
        if [[ -n "${seen[$dir]+set}" ]]; then
            continue
        fi
        seen[$dir]=1
        for f in "$dir"/calib-zig-*.json; do
            [[ -f "$f" ]] || continue
            mkdir -p "$dest"
            cp -p "$f" "$dest/"
            {
                printf '=== %s ===\n' "$f"
                cat "$f"
                printf '\n'
            } >> "$log"
            found=$((found + 1))
        done
    done
    echo "rtx-matrix: snapshotted $found calib-zig-*.json file(s) to $log"
}

clear_calib_for_arm() {
    local arm=$1
    local dest="$OUT_DIR/calib-cleared-$arm"
    local dir f
    for dir in "$CALIB_DIR" "${STATE_DIR:+$STATE_DIR/calib-zig}"; do
        [[ -n "$dir" && -d "$dir" ]] || continue
        for f in "$dir"/calib-zig-*.json; do
            [[ -f "$f" ]] || continue
            mkdir -p "$dest"
            mv "$f" "$dest/"
        done
    done
}

start_telemetry() {
    [[ "$TELEMETRY" == 1 ]] || return 0
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi dmon -i "$GPUS" -s pucmt -d "$DMON_INTERVAL" -o DT > "$OUT_DIR/dmon.log" 2>&1 &
        dmon_pid=$!
    else
        echo "rtx-matrix: note: nvidia-smi not found; skipping dmon telemetry" >&2
    fi
    if command -v iostat >/dev/null 2>&1; then
        iostat -xz "$DMON_INTERVAL" > "$OUT_DIR/iostat.log" 2>&1 &
        io_pid=$!
    else
        echo "rtx-matrix: note: iostat not found; skipping iostat telemetry" >&2
    fi
}

write_arm_config() {
    local arm=$1 rank=$2 out=$3
    {
        cat "$CONFIG"
        printf '\n# rtx-matrix arm %s overrides\n' "$arm"
        printf 'GPU_DEVICES=%s\n' "$GPUS"
        emit_arm_env "$arm"
        printf 'TF_DSV41_PHASES_OUT=%s\n' "$(phases_path_for "$arm" "$rank")"
        if [[ "$arm" == A5 && "$rank" == 0 ]]; then
            printf 'TF_DSV41_PROFILE=%s\n' "$(profile_path_for)"
        else
            printf 'unset TF_DSV41_PROFILE\n'
        fi
    } > "$out"
}

wait_ready() {
    local arm=$1 deadline=$((SECONDS + READY_TIMEOUT))
    while ((SECONDS < deadline)); do
        if [[ "$RUNNER" == native && -n "${rank_pids[0]:-}" ]] && ! kill -0 "${rank_pids[0]}" 2>/dev/null; then
            echo "rtx-matrix: rank 0 exited early while waiting for arm $arm (see $OUT_DIR/rank-${arm}-r0.log)" >&2
            return 1
        fi
        if curl -fsS -m 5 "${URL%/}/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 2
    done
    echo "rtx-matrix: timed out waiting ${READY_TIMEOUT}s for ${URL%/}/health on arm $arm" >&2
    return 1
}

collect_docker_artifacts() {
    local src_dir="$STATE_DIR/rtx-matrix-$RUN_ID"
    local f
    [[ -d "$src_dir" ]] || return 0
    for f in "$src_dir"/*; do
        [[ -f "$f" ]] || continue
        mv "$f" "$OUT_DIR/"
    done
    rmdir "$src_dir" 2>/dev/null || true
}

start_arm() {
    local arm=$1 r cfg
    if [[ "$CLEAR_CALIB" == 1 && "$RUNNER" != external ]]; then
        clear_calib_for_arm "$arm"
    fi
    if [[ "$RUNNER" == docker ]]; then
        mkdir -p "$STATE_DIR/rtx-matrix-$RUN_ID"
        for ((r = WORLD - 1; r >= 0; r--)); do
            cfg="$scratch/arm-${arm}-r${r}.env"
            write_arm_config "$arm" "$r" "$cfg"
            CONFIG="$cfg" TF_TP_DEVICE="$r" CONTAINER_PREFIX="$CONTAINER_PREFIX" \
                bash "$ROOT/scripts/run-zig.sh" "$r" --detach
        done
    elif [[ "$RUNNER" == native ]]; then
        rank_pids=()
        for ((r = WORLD - 1; r >= 0; r--)); do
            cfg="$scratch/arm-${arm}-r${r}.env"
            write_arm_config "$arm" "$r" "$cfg"
            CONFIG="$cfg" TF_TP_DEVICE="$r" \
                bash "$ROOT/scripts/run-zig-native.sh" "$r" \
                > >(redact_stream > "$OUT_DIR/rank-${arm}-r${r}.log") \
                2>&1 &
            rank_pids[r]=$!
        done
    fi
}

stop_arm() {
    local arm=$1 r
    if [[ "$RUNNER" == docker ]]; then
        for ((r = 0; r < WORLD; r++)); do
            docker logs "${CONTAINER_PREFIX}-r${r}" 2>&1 | redact_stream > "$OUT_DIR/rank-${arm}-r${r}.log" || true
        done
        stop_docker_ranks
        collect_docker_artifacts
    elif [[ "$RUNNER" == native ]]; then
        stop_native_ranks
    fi
}

dump_calib
start_telemetry

completed=()
for arm in "${arms[@]}"; do
    echo "rtx-matrix: === starting arm $arm ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
    emit_arm_env "$arm" > "$OUT_DIR/arm-env-${arm}.txt"
    start_arm "$arm"
    if ! wait_ready "$arm"; then
        stop_arm "$arm"
        exit 1
    fi
    speed_out="$OUT_DIR/speed-${arm}.json"
    speed_rc=0
    python3 "$ROOT/bench/speed.py" \
        --url "$URL" \
        --suite "$SUITE" \
        --lengths "$LENGTHS" \
        --tokens "$TOKENS" \
        --prompts "$PROMPTS" \
        --streams "$STREAMS" \
        --reps "$REPS" \
        --health \
        --label "$arm" \
        --out "$speed_out" \
        ${extra_args[@]+"${extra_args[@]}"} || speed_rc=$?
    stop_arm "$arm"
    if ((speed_rc != 0)); then
        echo "rtx-matrix: speed.py failed for arm $arm (exit $speed_rc)" >&2
        exit "$speed_rc"
    fi
    completed+=("$speed_out")
done

if ((${#completed[@]} >= 2)); then
    echo "rtx-matrix: === comparison ==="
    python3 "$ROOT/bench/speed.py" --compare "${completed[@]}" | tee "$OUT_DIR/compare.txt" || true
fi
echo "rtx-matrix: results written to $OUT_DIR"

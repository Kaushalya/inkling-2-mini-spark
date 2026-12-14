#!/usr/bin/env bash
set -euo pipefail

# Run the starter accuracy + KL-divergence sweep across one or more serve.sh profiles.
#
# Usage:
#   ./scripts/run_eval_sweep.sh [options] [profile1 profile2 ...]
#
# Defaults to comparing: lossless tuned mxfp8 nvfp4 (with reasoning_effort=none).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PROFILES=()
OUT_ROOT="eval_results/budget128"
PORT="8000"
CONTAINER_NAME="inkling2-eval"
CACHE_DIR="${INKLING_CACHE_DIR:-$HOME/.cache/inkling-gb10}"
GPU_MEM_UTIL="0.65"
MAX_NUM_SEQS="16"
CONCURRENCY="16"
MAX_TOKENS="2048"
CRUX_MAX_TOKENS="1024"
REASONING_EFFORT="none"
# Note: thinking_token_budget=0 triggers a <|message_model|><|content_thinking|><|end_message|>
# control-token loop on Inkling 2 Mini; 128 cleanly caps reasoning with natural stops.
THINKING_BUDGET="128"
LIMIT="0"
TASKS="all"
HEALTH_TIMEOUT="420"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [profiles...]

Default profiles: lossless tuned mxfp8 nvfp4

Options:
  --out-root <dir>          Root directory for per-profile outputs (default: $OUT_ROOT)
  --port <port>             Local vLLM port (default: $PORT)
  --cache-dir <dir>         Persistent vLLM/Triton/CUDA cache dir (default: $CACHE_DIR)
  --gpu-mem-util <float>    GPU memory utilization (default: $GPU_MEM_UTIL)
  --max-num-seqs <int>      vLLM --max-num-seqs (default: $MAX_NUM_SEQS)
  --concurrency <int>       Eval client concurrency (default: $CONCURRENCY)
  --max-tokens <int>        Max output tokens per task (default: $MAX_TOKENS)
  --crux-max-tokens <int>   Max output tokens for CRUXEval (default: $CRUX_MAX_TOKENS)
  --reasoning-effort <val>  none|low|medium|high|default (default: $REASONING_EFFORT)
  --thinking-budget <int>   thinking_token_budget or 'none' to omit (default: $THINKING_BUDGET)
  --limit <int>             Max problems per generative task, 0=full (default: $LIMIT)
  --tasks <list>            Space-separated tasks or 'all' (default: $TASKS)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --crux-max-tokens) CRUX_MAX_TOKENS="$2"; shift 2 ;;
        --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
        --thinking-budget) THINKING_BUDGET="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            PROFILES+=("$1")
            shift
            ;;
    esac
done

if [[ ${#PROFILES[@]} -eq 0 ]]; then
    PROFILES=(lossless tuned mxfp8 nvfp4)
fi

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Error: $PYTHON_BIN not found. Run 'uv sync' first." >&2
    exit 1
fi

stop_server() {
    if docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
        echo "[sweep] Stopping container $CONTAINER_NAME..."
        docker stop "$CONTAINER_NAME" >/dev/null || true
    fi
    if docker ps -aq --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
}

trap stop_server EXIT

wait_for_health() {
    local url="http://127.0.0.1:${PORT}/health"
    local start_ts
    start_ts="$(date +%s)"
    echo "[sweep] Waiting for server at $url (timeout ${HEALTH_TIMEOUT}s)..."
    while true; do
        if curl -sf "$url" >/dev/null 2>&1; then
            local elapsed=$(( $(date +%s) - start_ts ))
            echo "[sweep] Server ready in ${elapsed}s."
            return 0
        fi
        if ! docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
            echo "[sweep] ERROR: container $CONTAINER_NAME exited before becoming healthy!" >&2
            docker logs --tail 80 "$CONTAINER_NAME" 2>&1 || true
            return 1
        fi
        if (( $(date +%s) - start_ts >= HEALTH_TIMEOUT )); then
            echo "[sweep] ERROR: server timed out after ${HEALTH_TIMEOUT}s." >&2
            docker logs --tail 80 "$CONTAINER_NAME" 2>&1 || true
            return 1
        fi
        sleep 2
    done
}

mkdir -p "$OUT_ROOT"

for profile in "${PROFILES[@]}"; do
    echo ""
    echo "================================================================"
    echo "[sweep] Starting profile: $profile"
    echo "================================================================"
    stop_server

    ./serve.sh "$profile" \
        --name "$CONTAINER_NAME" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --cache-dir "$CACHE_DIR" \
        -e HF_HUB_OFFLINE=1 \
        -e VLLM_NO_USAGE_STATS=1 \
        -d \
        -- --max-num-seqs "$MAX_NUM_SEQS" --safetensors-load-strategy eager

    wait_for_health

    EVAL_ARGS=(
        -m scripts.eval_accuracy
        --base-url "http://127.0.0.1:${PORT}/v1"
        --label "$profile"
        --out-dir "$OUT_ROOT/$profile"
        --concurrency "$CONCURRENCY"
        --max-tokens "$MAX_TOKENS"
        --crux-max-tokens "$CRUX_MAX_TOKENS"
        --limit "$LIMIT"
    )
    if [[ "$REASONING_EFFORT" != "default" ]]; then
        EVAL_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
    fi
    if [[ "$THINKING_BUDGET" != "none" ]]; then
        EVAL_ARGS+=(--thinking-budget "$THINKING_BUDGET")
    fi
    # shellcheck disable=SC2206
    TASK_ARR=($TASKS)
    EVAL_ARGS+=(--tasks "${TASK_ARR[@]}")

    "$PYTHON_BIN" "${EVAL_ARGS[@]}"
    stop_server
done

if [[ ${#PROFILES[@]} -ge 2 ]]; then
    BASE_DIR="$OUT_ROOT/${PROFILES[0]}"
    CAND_DIRS=()
    for profile in "${PROFILES[@]:1}"; do
        CAND_DIRS+=("$OUT_ROOT/$profile")
    done
    echo ""
    echo "================================================================"
    echo "[sweep] Generating comparison report"
    echo "================================================================"
    python3 -m scripts.compare_eval \
        --baseline "$BASE_DIR" \
        --candidates "${CAND_DIRS[@]}" \
        --out-md "$OUT_ROOT/comparison.md" \
        --out-json "$OUT_ROOT/comparison.json"
fi

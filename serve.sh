#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PINNED_IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
BUILT_IMAGE_DEFAULT="inkling-2-mini-spark:latest"

TARGET_MODEL="thinkingmachines/Inkling-2-Mini"
TARGET_REVISION="c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DRAFT_MODEL="incoai/Inkling-2-Mini-DFlash2"
DRAFT_REVISION="4f9088ea66c21f2b99ed657d1941c306b03e84d2"

SPARSE_PREFILL_COMPILATION_CONFIG='{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512]}'
DRAFT_TOKENS=7
CACHE_DIR=""
DSPARK_SPECULATIVE_CONFIG='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

PROFILE="nvfp4"
PROFILE_SET="false"
SPECULATOR=""
SPECULATOR_SET="false"
IMAGE=""
DO_BUILD="false"
DO_PULL="false"
DRY_RUN="false"
DETACH="false"
ACTION="serve"
RUNTIME_PATCH="auto"

PORT="8000"
HOST="0.0.0.0"
MAX_MODEL_LEN="262144"
GPU_MEMORY_UTILIZATION="0.8"
CONTAINER_NAME="inkling2-mini"
HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"

PORT_MAPPINGS=()
EXTRA_ENV_ARGS=()
EXTRA_VLLM_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [profile] [options] [-- <extra vllm serve args>]

Serve Thinking Machines Inkling 2 Mini with Inco AI DFlash2 + SM12x Humming
optimizations on a single NVIDIA DGX Spark.

Profiles (default: nvfp4):
  nvfp4      Full Humming NVFP4 target dense/head/coda + GB10 tile tuning +
             MXFP8 DFlash2 backbone + NVFP4 DFlash2 lm_head + sparse prefill CG
             (lowest step latency, highest sampled/4-req/8-req throughput)
  mxfp8      Full Humming MXFP8 target dense/head/coda + MXFP8 DFlash2 backbone +
             NVFP4 DFlash2 lm_head + sparse prefill CG
             (similar greedy coding throughput to nvfp4 in the five-run sweep)
  tuned      Tuned W4A4/MXFP8 MoE and quantized draft (no extra target weight quantization)
  lossless   Draft-only NVFP4 head + MXFP8 backbone, stock target execution
  dflash2    Baseline unoptimized DFlash2 on pinned vLLM image (adapter mod only)
  dspark     Baseline bundled DSpark speculator on pinned vLLM image (no mods)

Options:
  --speculator <dflash2|dspark>  Speculative decoding method (default: dflash2,
                                 or dspark for the dspark profile; combine with
                                 nvfp4/mxfp8 to run target optimizations with DSpark)
  --draft-tokens <1-7>           DFlash2 proposals per step (default: 7)
  --cache-dir <dir>              Persist vLLM, Triton and CUDA compilation caches
  --build                        Build the pre-patched image ($BUILT_IMAGE_DEFAULT)
                                 from Dockerfile and run it
  --image <ref>                  Use a specific Docker image (skips runtime patching
                                 unless --runtime-patch is also passed)
  --runtime-patch                Force mounting and applying mods at container start
  --pull                         Pull the Docker image before starting
  --port <port>                  Server port (default: $PORT)
  --host <host>                  Bind host (default: $HOST)
  --max-model-len <tokens>       Max context length (default: $MAX_MODEL_LEN)
  --gpu-memory-utilization <f>   GPU memory fraction (default: $GPU_MEMORY_UTILIZATION)
  --name <container>             Docker container name (default: $CONTAINER_NAME)
  --hf-cache <dir>               Host Hugging Face cache dir (default: \$HF_HOME or ~/.cache/huggingface)
  -p, --publish <host:container> Publish port(s) instead of --network host (repeatable)
  -e, --env <KEY=VALUE>          Extra container env var (repeatable; overrides profile)
  -d, --detach                   Run container in the background
  --dry-run                      Print the docker command(s) without executing
  --stop                         Stop the running container (--name)
  --logs                         Follow logs of the running container (--name)
  -h, --help                     Show this help message

Examples:
  ./serve.sh                              # Launch nvfp4 profile (runtime-patched)
  ./serve.sh mxfp8 --port 8080 -d         # Launch mxfp8 profile in background on 8080
  ./serve.sh nvfp4 --build                # Build pre-patched image and launch nvfp4
  ./serve.sh lossless --dry-run           # Preview exact docker command
  ./serve.sh dspark                       # Launch baseline bundled DSpark speculator
  ./serve.sh nvfp4 --speculator dspark    # Launch nvfp4 target opts with DSpark
  ./serve.sh --stop                       # Stop running container
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        nvfp4|mxfp8|tuned|lossless|dflash2|dspark)
            if [[ "$PROFILE_SET" == "true" ]]; then
                echo "Error: Profile specified more than once ('$PROFILE' and '$1')." >&2
                exit 1
            fi
            PROFILE="$1"
            PROFILE_SET="true"
            shift
            ;;
        --draft-tokens)
            [[ $# -ge 2 && "${2:-}" =~ ^[1-7]$ ]] || { echo "Expected --draft-tokens 1-7" >&2; exit 1; }
            DRAFT_TOKENS="$2"
            shift 2
            ;;
        --cache-dir)
            [[ -n "${2:-}" && "$2" != -* && "$2" != *:* ]] || {
                echo "Expected --cache-dir <directory> (no colon in bind mount paths)" >&2
                exit 1
            }
            CACHE_DIR="$(realpath -m -- "$2")"
            shift 2
            ;;
        --speculator)
            [[ $# -ge 2 ]] || { echo "Error: --speculator requires an argument." >&2; exit 1; }
            SPECULATOR="$2"
            SPECULATOR_SET="true"
            shift 2
            ;;
        --speculator=*)
            SPECULATOR="${1#*=}"
            SPECULATOR_SET="true"
            shift
            ;;
        --build)
            DO_BUILD="true"
            shift
            ;;
        --image)
            [[ $# -ge 2 ]] || { echo "Error: --image requires an argument." >&2; exit 1; }
            IMAGE="$2"
            shift 2
            ;;
        --image=*)
            IMAGE="${1#*=}"
            shift
            ;;
        --runtime-patch)
            RUNTIME_PATCH="true"
            shift
            ;;
        --pull)
            DO_PULL="true"
            shift
            ;;
        --port)
            [[ $# -ge 2 ]] || { echo "Error: --port requires an argument." >&2; exit 1; }
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --host)
            [[ $# -ge 2 ]] || { echo "Error: --host requires an argument." >&2; exit 1; }
            HOST="$2"
            shift 2
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --max-model-len)
            [[ $# -ge 2 ]] || { echo "Error: --max-model-len requires an argument." >&2; exit 1; }
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --max-model-len=*)
            MAX_MODEL_LEN="${1#*=}"
            shift
            ;;
        --gpu-memory-utilization)
            [[ $# -ge 2 ]] || { echo "Error: --gpu-memory-utilization requires an argument." >&2; exit 1; }
            GPU_MEMORY_UTILIZATION="$2"
            shift 2
            ;;
        --gpu-memory-utilization=*)
            GPU_MEMORY_UTILIZATION="${1#*=}"
            shift
            ;;
        --name)
            [[ $# -ge 2 ]] || { echo "Error: --name requires an argument." >&2; exit 1; }
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --name=*)
            CONTAINER_NAME="${1#*=}"
            shift
            ;;
        --hf-cache)
            [[ $# -ge 2 ]] || { echo "Error: --hf-cache requires an argument." >&2; exit 1; }
            HF_CACHE_DIR="$2"
            shift 2
            ;;
        --hf-cache=*)
            HF_CACHE_DIR="${1#*=}"
            shift
            ;;
        -p|--publish)
            [[ $# -ge 2 ]] || { echo "Error: --publish requires an argument." >&2; exit 1; }
            PORT_MAPPINGS+=("$2")
            shift 2
            ;;
        -p=*|--publish=*)
            PORT_MAPPINGS+=("${1#*=}")
            shift
            ;;
        -e|--env)
            [[ $# -ge 2 ]] || { echo "Error: --env requires an argument." >&2; exit 1; }
            EXTRA_ENV_ARGS+=("-e" "$2")
            shift 2
            ;;
        -e=*|--env=*)
            EXTRA_ENV_ARGS+=("-e" "${1#*=}")
            shift
            ;;
        -d|--detach)
            DETACH="true"
            shift
            ;;
        --dry-run)
            DRY_RUN="true"
            shift
            ;;
        --stop)
            ACTION="stop"
            shift
            ;;
        --logs)
            ACTION="logs"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_VLLM_ARGS+=("$@")
            break
            ;;
        *)
            echo "Error: Unknown argument: $1" >&2
            echo "Run '$(basename "$0") --help' for usage." >&2
            exit 1
            ;;
    esac
done

print_cmd() {
    local out=""
    local arg
    for arg in "$@"; do
        printf -v out '%s%q ' "$out" "$arg"
    done
    echo "${out% }"
}

run_cmd() {
    if [[ "$DRY_RUN" == "true" ]]; then
        print_cmd "$@"
    else
        "$@"
    fi
}

if [[ "$ACTION" == "stop" ]]; then
    run_cmd docker stop "$CONTAINER_NAME"
    exit 0
fi

if [[ "$ACTION" == "logs" ]]; then
    run_cmd docker logs -f "$CONTAINER_NAME"
    exit 0
fi

# Resolve image and whether runtime patching is needed
if [[ "$DO_BUILD" == "true" ]]; then
    IMAGE="${IMAGE:-$BUILT_IMAGE_DEFAULT}"
    if [[ "$RUNTIME_PATCH" == "auto" ]]; then
        RUNTIME_PATCH="false"
    fi
elif [[ -n "$IMAGE" ]]; then
    if [[ "$RUNTIME_PATCH" == "auto" ]]; then
        if [[ "$IMAGE" == "$PINNED_IMAGE" ]]; then
            RUNTIME_PATCH="true"
        else
            RUNTIME_PATCH="false"
        fi
    fi
else
    IMAGE="$PINNED_IMAGE"
    if [[ "$RUNTIME_PATCH" == "auto" ]]; then
        RUNTIME_PATCH="true"
    fi
fi

# Resolve speculator and validate profile/speculator combinations
if [[ "$SPECULATOR_SET" == "false" ]]; then
    if [[ "$PROFILE" == "dspark" ]]; then
        SPECULATOR="dspark"
    else
        SPECULATOR="dflash2"
    fi
fi

case "$SPECULATOR" in
    dflash2|dspark)
        ;;
    *)
        echo "Error: Unknown speculator '$SPECULATOR' (expected 'dflash2' or 'dspark')." >&2
        exit 1
        ;;
esac

if [[ "$PROFILE" == "dspark" && "$SPECULATOR" == "dflash2" ]]; then
    echo "Error: Profile 'dspark' cannot be combined with '--speculator dflash2'." >&2
    exit 1
fi

if [[ "$PROFILE" == "dflash2" && "$SPECULATOR" == "dspark" ]]; then
    echo "Error: Profile 'dflash2' cannot be combined with '--speculator dspark'." >&2
    exit 1
fi

if [[ "$PROFILE" == "lossless" && "$SPECULATOR" == "dspark" ]]; then
    echo "Error: Profile 'lossless' only quantizes DFlash2; use the 'dspark' profile for target-lossless DSpark." >&2
    exit 1
fi

if [[ "$SPECULATOR" == "dspark" && ( "$PROFILE" == "tuned" || "$DRAFT_TOKENS" != 7 ) ]]; then
    echo "The tuned profile and variable draft lengths require DFlash2." >&2
    exit 1
fi

# Configure profile environment variables and vLLM arguments
PROFILE_ENV_ARGS=()
USE_DFLASH2_MOD="false"
USE_PERF_OPT="true"
USE_SPARSE_PREFILL_CG="false"

if [[ "$SPECULATOR" == "dflash2" ]]; then
    USE_DFLASH2_MOD="true"
    SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL}\",\"revision\":\"${DRAFT_REVISION}\",\"num_speculative_tokens\":${DRAFT_TOKENS},\"draft_sample_method\":\"probabilistic\"}"
else
    SPECULATIVE_CONFIG="$DSPARK_SPECULATIVE_CONFIG"
fi

case "$PROFILE" in
    nvfp4)
        PROFILE_ENV_ARGS+=(
            -e "INKLING2_OPT_MOE=coda_nvfp4"
            -e "INKLING2_OPT_W4A4_TUNE=1"
            -e "INKLING2_OPT_W4A16_TUNE=1"
            -e "INKLING2_OPT_TARGET_DENSE=nvfp4_all"
        )
        if [[ "$SPECULATOR" == "dflash2" ]]; then
            PROFILE_ENV_ARGS+=(
                -e "INKLING2_OPT_DFLASH_LMHEAD=nvfp4"
                -e "INKLING2_OPT_DFLASH_BACKBONE=mxfp8"
            )
        fi
        USE_SPARSE_PREFILL_CG="true"
        ;;
    mxfp8)
        PROFILE_ENV_ARGS+=(
            -e "INKLING2_OPT_MOE=mxfp8_only"
            -e "INKLING2_OPT_W4A4_TUNE=1"
            -e "INKLING2_OPT_MXFP8_MOE_TUNE=1"
            -e "INKLING2_OPT_TARGET_DENSE=mxfp8_all"
        )
        if [[ "$SPECULATOR" == "dflash2" ]]; then
            PROFILE_ENV_ARGS+=(
                -e "INKLING2_OPT_DFLASH_LMHEAD=nvfp4"
                -e "INKLING2_OPT_DFLASH_BACKBONE=mxfp8"
            )
        fi
        USE_SPARSE_PREFILL_CG="true"
        ;;
    tuned|lossless)
        if [[ "$PROFILE" == "tuned" ]]; then
            PROFILE_ENV_ARGS+=(
                -e "INKLING2_OPT_MOE=mxfp8_only"
                -e "INKLING2_OPT_W4A4_TUNE=1"
                -e "INKLING2_OPT_MXFP8_MOE_TUNE=1"
            )
        fi
        PROFILE_ENV_ARGS+=(
            -e "INKLING2_OPT_DFLASH_LMHEAD=nvfp4"
            -e "INKLING2_OPT_DFLASH_BACKBONE=mxfp8"
        )
        ;;
    dflash2|dspark)
        USE_PERF_OPT="false"
        ;;
esac

VLLM_ARGS=(
    vllm serve "$TARGET_MODEL"
    --revision "$TARGET_REVISION"
    --tokenizer-revision "$TARGET_REVISION"
    --host "$HOST"
    --port "$PORT"
    --tensor-parallel-size 1
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --reasoning-parser inkling
    --enable-auto-tool-choice
    --tool-call-parser inkling
    --moe-backend humming
)

if [[ "$USE_SPARSE_PREFILL_CG" == "true" ]]; then
    VLLM_ARGS+=(--compilation-config "$SPARSE_PREFILL_COMPILATION_CONFIG")
fi

VLLM_ARGS+=(--speculative-config "$SPECULATIVE_CONFIG")

if [[ ${#EXTRA_VLLM_ARGS[@]} -gt 0 ]]; then
    VLLM_ARGS+=("${EXTRA_VLLM_ARGS[@]}")
fi

# Build or pull if requested
if [[ "$DO_BUILD" == "true" ]]; then
    run_cmd docker build -t "$IMAGE" "$SCRIPT_DIR"
elif [[ "$DO_PULL" == "true" ]]; then
    run_cmd docker pull "$IMAGE"
fi

if [[ "$DRY_RUN" != "true" ]]; then
    mkdir -p "$HF_CACHE_DIR"
fi

DOCKER_CMD=(
    docker run
    --gpus all
    --rm
    --ipc=host
    --ulimit memlock=-1:-1
    --ulimit nofile=65536:65536
    --name "$CONTAINER_NAME"
)

if [[ "$DETACH" == "true" ]]; then
    DOCKER_CMD+=(-d)
fi

if [[ ${#PORT_MAPPINGS[@]} -gt 0 ]]; then
    for mapping in "${PORT_MAPPINGS[@]}"; do
        DOCKER_CMD+=(-p "$mapping")
    done
else
    DOCKER_CMD+=(--network host)
fi

DOCKER_CMD+=(
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface"
    -e "VLLM_HOST_IP=127.0.0.1"
    -e "NCCL_SOCKET_IFNAME=lo"
    -e "NCCL_IB_DISABLE=1"
    -e "GLOO_SOCKET_IFNAME=lo"
    -e "TP_SOCKET_IFNAME=lo"
    -e "NCCL_IGNORE_CPU_AFFINITY=1"
)

if [[ -n "$CACHE_DIR" ]]; then
    if [[ "$DRY_RUN" != "true" ]]; then
        mkdir -p -- "$CACHE_DIR"
    fi
    DOCKER_CMD+=(
        -v "$CACHE_DIR:/opt/inkling-cache"
        -e VLLM_CACHE_ROOT=/opt/inkling-cache/vllm
        -e TRITON_CACHE_DIR=/opt/inkling-cache/triton
        -e HUMMING_CACHE_DIR=/opt/inkling-cache/humming
        -e CUDA_CACHE_PATH=/opt/inkling-cache/cuda
        -e TORCHINDUCTOR_CACHE_DIR=/opt/inkling-cache/inductor
    )
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
    DOCKER_CMD+=(-e HF_TOKEN)
fi

if [[ ${#PROFILE_ENV_ARGS[@]} -gt 0 ]]; then
    DOCKER_CMD+=("${PROFILE_ENV_ARGS[@]}")
fi

if [[ ${#EXTRA_ENV_ARGS[@]} -gt 0 ]]; then
    DOCKER_CMD+=("${EXTRA_ENV_ARGS[@]}")
fi

PATCH_STEPS=()
if [[ "$USE_DFLASH2_MOD" == "true" ]]; then
    PATCH_STEPS+=("/opt/inkling2-mods/inkling2-dflash2/run.sh")
fi
if [[ "$USE_PERF_OPT" == "true" ]]; then
    PATCH_STEPS+=("/opt/inkling2-mods/inkling2-perf-opt/run.sh")
fi

if [[ "$RUNTIME_PATCH" == "true" && ${#PATCH_STEPS[@]} -gt 0 ]]; then
    PATCH_CMD=""
    for step in "${PATCH_STEPS[@]}"; do
        PATCH_CMD+="${step} && "
    done
    # shellcheck disable=SC2016
    PATCH_CMD+='exec "$@"'
    DOCKER_CMD+=(
        -v "${SCRIPT_DIR}/mods:/opt/inkling2-mods:ro"
        --entrypoint bash
        "$IMAGE"
        -c
        "$PATCH_CMD"
        --
        "${VLLM_ARGS[@]}"
    )
else
    DOCKER_CMD+=(
        --entrypoint ""
        "$IMAGE"
        "${VLLM_ARGS[@]}"
    )
fi

run_cmd "${DOCKER_CMD[@]}"

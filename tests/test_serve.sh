#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVE="$PROJECT_DIR/serve.sh"

bash -n "$SERVE"

assert_contains() {
    local haystack="$1"
    local needle="$2"
    local desc="$3"
    if ! grep -qF -- "$needle" <<<"$haystack"; then
        echo "[FAIL] $desc: missing '$needle'" >&2
        echo "Output was:" >&2
        echo "$haystack" >&2
        exit 1
    fi
}

assert_not_contains() {
    local haystack="$1"
    local needle="$2"
    local desc="$3"
    if grep -qF -- "$needle" <<<"$haystack"; then
        echo "[FAIL] $desc: unexpected '$needle'" >&2
        echo "Output was:" >&2
        echo "$haystack" >&2
        exit 1
    fi
}

# 1. Default / nvfp4 profile (runtime-patched)
out="$("$SERVE" nvfp4 --dry-run)"
assert_contains "$out" "INKLING2_OPT_MOE=coda_nvfp4" "nvfp4 moe"
assert_contains "$out" "INKLING2_OPT_W4A4_TUNE=1" "nvfp4 w4a4 tune"
assert_contains "$out" "INKLING2_OPT_W4A16_TUNE=1" "nvfp4 w4a16 tune"
assert_contains "$out" "INKLING2_OPT_DFLASH_LMHEAD=nvfp4" "nvfp4 draft head"
assert_contains "$out" "INKLING2_OPT_DFLASH_BACKBONE=mxfp8" "nvfp4 draft backbone"
assert_contains "$out" "INKLING2_OPT_TARGET_DENSE=nvfp4_all" "nvfp4 target dense"
assert_contains "$out" "prefill_cudagraph_capture_token_sizes" "nvfp4 sparse prefill CG"
assert_contains "$out" "/opt/inkling2-mods/inkling2-perf-opt/run.sh" "nvfp4 runtime patch"
assert_contains "$out" "--moe-backend humming" "nvfp4 humming backend"
assert_contains "$out" "thinkingmachines/Inkling-2-Mini" "nvfp4 model"
assert_contains "$out" "incoai/Inkling-2-Mini-DFlash2" "nvfp4 draft model"

# 2. mxfp8 profile
out="$("$SERVE" mxfp8 --dry-run)"
assert_contains "$out" "INKLING2_OPT_MOE=mxfp8_only" "mxfp8 moe"
assert_contains "$out" "INKLING2_OPT_DFLASH_LMHEAD=nvfp4" "mxfp8 draft head"
assert_contains "$out" "INKLING2_OPT_DFLASH_BACKBONE=mxfp8" "mxfp8 draft backbone"
assert_contains "$out" "INKLING2_OPT_TARGET_DENSE=mxfp8_all" "mxfp8 target dense"
assert_contains "$out" "prefill_cudagraph_capture_token_sizes" "mxfp8 sparse prefill CG"
assert_not_contains "$out" "INKLING2_OPT_W4A4_TUNE" "mxfp8 no w4a4 tune"

# 3. lossless profile
out="$("$SERVE" lossless --dry-run)"
assert_contains "$out" "INKLING2_OPT_DFLASH_LMHEAD=nvfp4" "lossless draft head"
assert_contains "$out" "INKLING2_OPT_DFLASH_BACKBONE=mxfp8" "lossless draft backbone"
assert_not_contains "$out" "INKLING2_OPT_MOE" "lossless no moe opt"
assert_not_contains "$out" "INKLING2_OPT_TARGET_DENSE" "lossless no target dense opt"
assert_not_contains "$out" "prefill_cudagraph_capture_token_sizes" "lossless no sparse prefill CG"

# 4. dflash2 baseline profile
out="$("$SERVE" dflash2 --dry-run)"
assert_contains "$out" "/opt/inkling2-mods/inkling2-dflash2/run.sh" "dflash2 adapter"
assert_not_contains "$out" "inkling2-perf-opt/run.sh" "dflash2 skips perf opt"
assert_not_contains "$out" "INKLING2_OPT_" "dflash2 no opt env"

# 5. Pre-patched image mode (--build)
out="$("$SERVE" nvfp4 --build --port 8080 -d --dry-run)"
assert_contains "$out" "docker build -t inkling-2-mini-spark:latest" "build command"
assert_contains "$out" "inkling-2-mini-spark:latest" "uses built image"
assert_contains "$out" "--port 8080" "custom port"
assert_contains "$out" " -d " "detach flag"
assert_not_contains "$out" "/opt/inkling2-mods/inkling2-dflash2/run.sh" "pre-patched skips runtime mod"

# 6. Custom port publish + extra vLLM args
out="$("$SERVE" mxfp8 -p 8000:8000 -e INKLING2_OPT_TARGET_DENSE=mxfp8 --dry-run -- --max-num-seqs 16)"
assert_contains "$out" "-p 8000:8000" "publish port"
assert_not_contains "$out" "--network host" "publish disables host network"
assert_contains "$out" "--max-num-seqs 16" "extra vllm args"

echo "[PASS] serve.sh dry-run tests passed for all profiles and modes"

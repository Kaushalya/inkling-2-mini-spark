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

assert_fails() {
    local desc="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        echo "[FAIL] $desc: expected non-zero exit" >&2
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
assert_contains "$out" "INKLING2_OPT_W4A4_TUNE=1" "mxfp8 w4a4 tune"
assert_contains "$out" "INKLING2_OPT_MXFP8_MOE_TUNE=1" "mxfp8 moe tune"
assert_contains "$out" "INKLING2_OPT_DFLASH_LMHEAD=nvfp4" "mxfp8 draft head"
assert_contains "$out" "INKLING2_OPT_DFLASH_BACKBONE=mxfp8" "mxfp8 draft backbone"
assert_contains "$out" "INKLING2_OPT_TARGET_DENSE=mxfp8_all" "mxfp8 target dense"
assert_contains "$out" "prefill_cudagraph_capture_token_sizes" "mxfp8 sparse prefill CG"

# 3. lossless profile
out="$("$SERVE" lossless --dry-run)"
assert_not_contains "$out" "INKLING2_OPT_MOE=mxfp8_only" "lossless moe"
assert_not_contains "$out" "INKLING2_OPT_W4A4_TUNE=1" "lossless w4a4 tune"
assert_not_contains "$out" "INKLING2_OPT_MXFP8_MOE_TUNE=1" "lossless mxfp8 moe tune"
assert_contains "$out" "INKLING2_OPT_DFLASH_LMHEAD=nvfp4" "lossless draft head"
assert_contains "$out" "INKLING2_OPT_DFLASH_BACKBONE=mxfp8" "lossless draft backbone"
assert_not_contains "$out" "INKLING2_OPT_TARGET_DENSE" "lossless no target dense opt"
assert_not_contains "$out" "prefill_cudagraph_capture_token_sizes" "lossless no sparse prefill CG"

out="$("$SERVE" tuned --dry-run)"
assert_contains "$out" "INKLING2_OPT_MOE=mxfp8_only" "tuned coda"
assert_contains "$out" "INKLING2_OPT_W4A4_TUNE=1" "tuned routing"
assert_contains "$out" "INKLING2_OPT_MXFP8_MOE_TUNE=1" "tuned coda schedule"
assert_not_contains "$out" "INKLING2_OPT_TARGET_DENSE" "no target dense quantization"
out="$("$SERVE" --draft-tokens 5 --cache-dir /tmp/inkling-cache --dry-run)"
assert_contains "$out" 'num_speculative_tokens\":5' "shorter proposals"
assert_contains "$out" 'TRITON_CACHE_DIR=/opt/inkling-cache/triton' "kernel cache"
assert_fails "missing cache path" "$SERVE" --dry-run --cache-dir
assert_fails "cache path consumes option" "$SERVE" --dry-run --cache-dir --dry-run
assert_fails "cache path with colon" "$SERVE" --cache-dir /tmp/cache:ro --dry-run
assert_fails "no proposals" "$SERVE" --draft-tokens 0 --dry-run
assert_fails "too many proposals" "$SERVE" --draft-tokens 8 --dry-run
assert_fails "dspark with variable length" "$SERVE" dspark --draft-tokens 3 --dry-run
assert_fails "tuned dspark" "$SERVE" tuned --speculator dspark --dry-run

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

# 7. dspark baseline profile (no mods, bundled DSpark speculator)
out="$("$SERVE" dspark --dry-run)"
assert_contains "$out" '\"method\":\"dspark\"' "dspark method"
assert_contains "$out" "--moe-backend humming" "dspark humming backend"
assert_contains "$out" "thinkingmachines/Inkling-2-Mini" "dspark model"
assert_not_contains "$out" "incoai/Inkling-2-Mini-DFlash2" "dspark no dflash2 draft model"
assert_not_contains "$out" "/opt/inkling2-mods" "dspark skips mod mount"
assert_not_contains "$out" "INKLING2_OPT_" "dspark no opt env"

# 8. Target optimization profiles combined with --speculator dspark
out="$("$SERVE" nvfp4 --speculator dspark --dry-run)"
assert_contains "$out" '\"method\":\"dspark\"' "nvfp4+dspark method"
assert_contains "$out" "INKLING2_OPT_MOE=coda_nvfp4" "nvfp4+dspark moe"
assert_contains "$out" "INKLING2_OPT_W4A4_TUNE=1" "nvfp4+dspark w4a4 tune"
assert_contains "$out" "INKLING2_OPT_W4A16_TUNE=1" "nvfp4+dspark w4a16 tune"
assert_contains "$out" "INKLING2_OPT_TARGET_DENSE=nvfp4_all" "nvfp4+dspark target dense"
assert_contains "$out" "prefill_cudagraph_capture_token_sizes" "nvfp4+dspark sparse prefill CG"
assert_contains "$out" "/opt/inkling2-mods/inkling2-perf-opt/run.sh" "nvfp4+dspark perf opt mod"
assert_not_contains "$out" "inkling2-dflash2/run.sh" "nvfp4+dspark skips dflash2 mod"
assert_not_contains "$out" "INKLING2_OPT_DFLASH_" "nvfp4+dspark no dflash env"
assert_not_contains "$out" "incoai/Inkling-2-Mini-DFlash2" "nvfp4+dspark no dflash2 draft"

out="$("$SERVE" mxfp8 --speculator=dspark --dry-run)"
assert_contains "$out" '\"method\":\"dspark\"' "mxfp8+dspark method"
assert_contains "$out" "INKLING2_OPT_MOE=mxfp8_only" "mxfp8+dspark moe"
assert_contains "$out" "INKLING2_OPT_TARGET_DENSE=mxfp8_all" "mxfp8+dspark target dense"
assert_contains "$out" "/opt/inkling2-mods/inkling2-perf-opt/run.sh" "mxfp8+dspark perf opt mod"
assert_not_contains "$out" "inkling2-dflash2/run.sh" "mxfp8+dspark skips dflash2 mod"
assert_not_contains "$out" "INKLING2_OPT_DFLASH_" "mxfp8+dspark no dflash env"

out="$("$SERVE" dspark --image inkling-2-mini-spark:latest --dry-run)"
assert_contains "$out" "inkling-2-mini-spark:latest" "dspark custom image"
assert_contains "$out" '\"method\":\"dspark\"' "dspark custom image method"

# 9. Invalid speculator combinations fail cleanly
assert_fails "dflash2 + dspark" "$SERVE" dflash2 --speculator dspark --dry-run
assert_fails "dspark + dflash2" "$SERVE" dspark --speculator dflash2 --dry-run
assert_fails "lossless + dspark" "$SERVE" lossless --speculator dspark --dry-run
assert_fails "unknown speculator" "$SERVE" --speculator invalid --dry-run

# 10. Custom pre-patched image vs --runtime-patch override, plus --stop / --logs
out="$("$SERVE" nvfp4 --image custom/inkling:v1 --dry-run)"
assert_contains "$out" "custom/inkling:v1" "custom image"
assert_not_contains "$out" "/opt/inkling2-mods/inkling2-dflash2/run.sh" "custom image skips runtime patch"

out="$("$SERVE" nvfp4 --image custom/inkling:v1 --runtime-patch --dry-run)"
assert_contains "$out" "/opt/inkling2-mods/inkling2-dflash2/run.sh" "runtime-patch forces mod mount"

out="$("$SERVE" --stop --name test-ct --dry-run)"
assert_contains "$out" "docker stop test-ct" "stop container"

out="$("$SERVE" --logs --name test-ct --dry-run)"
assert_contains "$out" "docker logs -f test-ct" "logs container"

echo "[PASS] serve.sh dry-run tests passed for all profiles and modes"

#!/usr/bin/env bash
# Optional integration check. Uses the cached upstream image and no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
image=$(sed -n 's/^FROM //p' Dockerfile)
[[ "$image" == vllm/vllm-openai@sha256:* ]]
./serve.sh --dry-run | grep -Fq "$image"
docker run --rm --pull=never --network none --entrypoint bash \
    -v "$PWD/mods:/opt/inkling2-mods:ro" "$image" -ec '
    for pass in 1 2; do
        /opt/inkling2-mods/inkling2-dflash2/run.sh
        /opt/inkling2-mods/inkling2-perf-opt/run.sh
    done
'

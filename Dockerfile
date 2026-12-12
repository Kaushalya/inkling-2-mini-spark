# Pre-patched single-DGX-Spark image for Thinking Machines Inkling 2 Mini
# with Inco AI DFlash2 speculative decoding and SM12x Humming optimizations.
#
# Build:
#   docker build -t inkling-2-mini-spark:latest .
#
# Run with any optimization profile via ./serve.sh:
#   ./serve.sh nvfp4 --image inkling-2-mini-spark:latest
#   ./serve.sh mxfp8 --image inkling-2-mini-spark:latest
#   ./serve.sh tuned --image inkling-2-mini-spark:latest
#   ./serve.sh lossless --image inkling-2-mini-spark:latest
#   ./serve.sh dflash2 --image inkling-2-mini-spark:latest
#   ./serve.sh dspark --image inkling-2-mini-spark:latest

FROM vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e

COPY mods/inkling2-dflash2 /opt/inkling2-mods/inkling2-dflash2
COPY mods/inkling2-perf-opt /opt/inkling2-mods/inkling2-perf-opt

RUN /opt/inkling2-mods/inkling2-dflash2/run.sh \
    && /opt/inkling2-mods/inkling2-perf-opt/run.sh \
    && touch /opt/inkling2-mods/.prepatched

LABEL org.inkling2.prepatched="true" \
      org.inkling2.base-image="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"

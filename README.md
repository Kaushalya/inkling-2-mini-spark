# Inkling 2 Mini on DGX Spark

Standalone packaging of the single-NVIDIA-DGX-Spark (GB10, SM 12.1) DFlash2 adapter and Humming SM12x performance optimizations for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).

All optimizations layer cleanly on top of the pinned upstream vLLM image (`vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`) — no vLLM rebuild required.

## Quick Start

### Option 1: Zero-build launch (runtime patching)

`./serve.sh` pulls/uses the pinned upstream `vllm/vllm-openai` image, mounts `mods/` read-only, applies the patches at container startup (~1 s), and launches `vllm serve`:

```bash
# Default: nvfp4 profile (lowest step latency, highest sampled & concurrent throughput)
./serve.sh

# Or pick a specific profile:
./serve.sh nvfp4
./serve.sh mxfp8
./serve.sh lossless
./serve.sh dflash2
./serve.sh dspark

# Or combine target optimizations with the bundled DSpark speculator:
./serve.sh nvfp4 --speculator dspark
./serve.sh mxfp8 --speculator dspark
```

### Option 2: Pre-patched Docker image

Bake both mods into a lightweight derived image (~2 s build) so container startup skips patching:

```bash
# Build and launch
./serve.sh nvfp4 --build

# Or build once and switch profiles at runtime via env vars
docker build -t inkling-2-mini-spark:latest .
./serve.sh mxfp8 --image inkling-2-mini-spark:latest
```

### Common Launcher Options

```bash
./serve.sh nvfp4 --port 8080 -d          # Run detached on port 8080
./serve.sh --logs                        # Follow container logs
./serve.sh --stop                        # Stop running container
./serve.sh mxfp8 --dry-run               # Print exact docker command without running
./serve.sh nvfp4 -- --max-num-seqs 32    # Pass extra arguments to vllm serve
```

> **Hugging Face cache & auth:** `./serve.sh` mounts `${HF_HOME:-$HOME/.cache/huggingface}` into `/root/.cache/huggingface` and forwards `HF_TOKEN` if set in your environment.

## Optimization Profiles

![Inkling 2 Mini single-DGX-Spark TPS comparison across major experiments](docs/inkling-2-mini-tps-comparison.png)

Controlled single-DGX-Spark measurements (**mean ± 95% CI, `n=5` runs per benchmark**, GB10 SM 12.1, 119 GiB unified memory, 262K max context):

| Profile | Precision | Coding (tok/s) | Mean Step | Sampled (tok/s) | 4-req (tok/s) | 8-req (tok/s) | Prefill 32K (tok/s) | Decode 41K (tok/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dspark` | Lossless | ~36.1 | — | — | 74.7 | — | — | — | Stock bundled DSpark speculator (no mods); pair with `nvfp4`/`mxfp8` via `--speculator dspark` |
| `dflash2` | Lossless | 56.5 ± 0.4 | 59.8 ms | 51.9 ± 1.8 | 96.9 ± 7.7 | 156.3 ± 2.8 | 2,749 ± 203 | 44.4 ± 1.8 | Unoptimized pinned DFlash2 baseline |
| `lossless` | Lossless | 64.7 ± 0.9 | 52.8 ms | 61.3 ± 3.1 | 105.7 ± 8.0 | 168.4 ± 3.8 | 3,261 ± 39 | 49.9 ± 2.3 | **Zero extra target quantization** + GB10-tuned Humming W4A4/MXFP8 MoE & DFlash2 kernels |
| `mxfp8` | Quantized | 73.4 ± 0.7 | 46.6 ms | 71.4 ± 4.2 | 119.8 ± 2.9 | 177.4 ± 12.9 | 3,222 ± 29 | 54.0 ± 2.8 | 8-bit target dense/head/coda + GB10-tuned Humming kernels |
| `nvfp4` | Quantized | **74.3 ± 2.0** | **41.7 ms** | **76.1 ± 3.0** | **133.0 ± 9.2** | **194.4 ± 8.6** | **3,283 ± 20** | **60.3 ± 1.3** | Fastest across every workload; lowest weight footprint (17.58 GiB, 1.508M KV tok) |

See the full benchmark sweep, kernel profile, and quality verification results in:
- [docs/inkling-2-mini-optimization-benchmarks.md](docs/inkling-2-mini-optimization-benchmarks.md)
- [docs/inkling-2-mini-spark-findings.html](docs/inkling-2-mini-spark-findings.html)

## Repository Layout

```text
.
├── Dockerfile                                    # Optional pre-patched image on top of pinned vLLM
├── serve.sh                                      # Single-Spark launcher with profile presets
├── mods/
│   ├── inkling2-dflash2/                         # DFlash2 adapter for Inkling 2 Mini loop captures
│   └── inkling2-perf-opt/                        # Env-configurable Humming SM12x quantization & tuning
├── docs/
│   ├── inkling-2-mini-tps-comparison.png         # TPS progression chart across major experiments
│   ├── inkling-2-mini-optimization-benchmarks.md # Full 17-config sweep & CUDA kernel profile
│   └── inkling-2-mini-spark-findings.html        # Interactive HTML benchmark report
├── scripts/
│   ├── bench_5x.py                               # 5-run statistical benchmark suite (mean, variance, 95% CI)
│   └── plot_benchmarks.py                        # Reproducible generator for the TPS figure with 95% CI bars
└── tests/
    ├── test_inkling2_dflash2_mod.sh              # Unit test for DFlash2 adapter patcher
    ├── test_inkling2_perf_opt_mod.sh             # Unit test for SM12x optimization patcher
    └── test_serve.sh                             # Dry-run & CLI tests for serve.sh
```

## Fine-Grained Environment Controls

All optimizations in `mods/inkling2-perf-opt` are controlled via environment variables and can be overridden with `-e KEY=VAL` on `./serve.sh`. See [mods/inkling2-perf-opt/README.md](mods/inkling2-perf-opt/README.md) for the full table of variables (`INKLING2_OPT_MOE`, `INKLING2_OPT_TARGET_DENSE`, `INKLING2_OPT_DFLASH_LMHEAD`, `INKLING2_OPT_DFLASH_BACKBONE`, `INKLING2_OPT_W4A4_TUNE`, `INKLING2_OPT_W4A16_TUNE`).

## Tests

No GPU or Docker daemon is required to run the unit tests:

```bash
./tests/test_inkling2_dflash2_mod.sh
./tests/test_inkling2_perf_opt_mod.sh
./tests/test_serve.sh
```

To enable the tracked `pre-push` hook (runs `ruff check .` plus shell/Python syntax checks before every push):

```bash
git config core.hooksPath .githooks
```

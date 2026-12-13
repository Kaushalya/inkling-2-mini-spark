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
./serve.sh tuned      # Previously named lossless, with tuned target MoE kernels
./serve.sh lossless   # Quantize the draft only, preserve target execution
./serve.sh dflash2
./serve.sh dspark

# Or combine target optimizations with the bundled DSpark speculator:
./serve.sh nvfp4 --speculator dspark
./serve.sh mxfp8 --speculator dspark
```

#### Faster restarts

For repeated launches with spare RAM, use persistent compilation caches and eager loading on the local SSD. In the [December checks](docs/VALIDATION.md), the same NVFP4 configuration reached `/health` in 41 seconds with eager loading versus 130 seconds with the default loader. Eager loading temporarily consumes more host memory. The default loader remains available by omitting the final two arguments.

```bash
./serve.sh nvfp4 --host 127.0.0.1 --cache-dir "$HOME/.cache/inkling-gb10" \
    --gpu-memory-utilization 0.60 -- --max-num-seqs 8 --safetensors-load-strategy eager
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
./serve.sh nvfp4 --draft-tokens 5 --dry-run  # Experimental shorter DFlash2 block
./serve.sh nvfp4 --cache-dir "$HOME/.cache/inkling-gb10"  # Reuse compiled kernels
./serve.sh nvfp4 -- --max-num-seqs 32    # Pass extra arguments to vllm serve
```

> **Hugging Face cache & auth:** `./serve.sh` mounts `${HF_HOME:-$HOME/.cache/huggingface}` into `/root/.cache/huggingface` and forwards `HF_TOKEN` if set in your environment.

## Optimization Profiles

**Profile migration.** Use `tuned` to reproduce the previous `lossless` settings. It retains target weight precision but changes the coda activation math. The new `lossless` profile leaves the target path unchanged and quantizes only the draft. Verify output agreement on your workload. Rebuild older pre-patched images before switching profiles.

### December 2026 benchmarks

**Draft length.** Seven proposals remain the default. In the [extended DFlash2 sweep](docs/DRAFT_LENGTHS.md), eight proposals came close to seven, while eleven and fifteen were slower and each failed one SQL check.

**Long coding requests.** With NVFP4 and seven DFlash2 proposals, a per-request `thinking_token_budget` of 512 produced visible code on 6/6 tasks within 4,096 tokens, up from 2/6. Three still hit the limit. The budget changes answers and remains opt-in. See the [long-generation measurements and request settings](docs/LONG_GENERATIONS.md).

![512-token coding and sampled decode throughput on the DGX Spark](docs/inkling-2-mini-gb10-decode.png)

See the [December validation report](docs/VALIDATION.md) for the [short-output and concurrency](docs/VALIDATION.md#draft-length), [prefill](docs/VALIDATION.md#prefill-and-active-chat-latency), [startup](docs/VALIDATION.md#startup) and [long-context](docs/VALIDATION.md#long-context-and-retrieval) charts.

### November 2026 benchmarks

The chart and table below describe the **historical five-run sweep** before the harness corrections. The older DSpark observations have no five-run intervals.

![Inkling 2 Mini single-DGX-Spark TPS comparison across major experiments](docs/inkling-2-mini-tps-comparison.png)

Controlled single-DGX-Spark measurements (**mean ± 95% CI, `n=5` runs per benchmark**, GB10 SM 12.1, 119 GiB unified memory, 262K max context):

| Profile | Precision | Coding (tok/s) | Mean Step | Sampled (tok/s) | 4-req (tok/s) | 8-req (tok/s) | Prefill 32K (tok/s) | Decode 41K (tok/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dspark` | Native weights | ~36.1 | — | — | 74.7 | — | — | — | Stock bundled DSpark speculator (no mods); pair with `nvfp4`/`mxfp8` via `--speculator dspark` |
| `dflash2` | Native weights | 56.5 ± 0.4 | 59.8 ms | 51.9 ± 1.8 | 96.9 ± 7.7 | 156.3 ± 2.8 | 2,749 ± 203 | 44.4 ± 1.8 | Unoptimized pinned DFlash2 baseline |
| `tuned` | Native weights | 64.7 ± 0.9 | 52.8 ms | 61.3 ± 3.1 | 105.7 ± 8.0 | 168.4 ± 3.8 | 3,261 ± 39 | 49.9 ± 2.3 | **Zero extra target quantization** + GB10-tuned Humming W4A4/MXFP8 MoE & DFlash2 kernels |
| `mxfp8` | Quantized | 73.4 ± 0.7 | 46.6 ms | 71.4 ± 4.2 | 119.8 ± 2.9 | 177.4 ± 12.9 | 3,222 ± 29 | 54.0 ± 2.8 | 8-bit target dense/head/coda + GB10-tuned Humming kernels |
| `nvfp4` | Quantized | **74.3 ± 2.0** | **41.7 ms** | **76.1 ± 3.0** | **133.0 ± 9.2** | **194.4 ± 8.6** | **3,283 ± 20** | **60.3 ± 1.3** | Highest observed means. Coding is close to MXFP8. Smallest measured footprint (17.58 GiB, 1.508M KV tok) |

See the full benchmark sweep, kernel profile, and quality verification results in:
- [docs/inkling-2-mini-optimization-benchmarks.md](docs/inkling-2-mini-optimization-benchmarks.md)
- [docs/inkling-2-mini-spark-findings.html](docs/inkling-2-mini-spark-findings.html)

## Reproducing a comparison

Use one idle, dedicated server at a time. For example, start `./serve.sh dflash2 --host 127.0.0.1` and run the first command below from another terminal. After it finishes, stop that server and start `./serve.sh lossless --host 127.0.0.1` for the second command.

```bash
python3 scripts/bench_5x.py --workloads coding --runs 6 --label reference --out runs.json
python3 scripts/bench_5x.py --workloads coding --runs 6 --label draft-only --compare reference --out runs.json
```

For a throughput sweep, run the following against each profile with a distinct label. Keep the same seed and restart the server between profiles to avoid cross-run prefix reuse.

```bash
python3 scripts/bench_5x.py --runs 6 --seed 42 --label nvfp4-k7 --out runs.json
```

The harness appends each run, including per-request timing, token and text hashes, prompt lengths, available cache statistics, and per-position acceptance counters. It uses the server's `/tokenize` endpoint to size templated prompts before timing. `--workloads` defaults to `coding sampled c4 c8 prefill long`. The optional `mixed` test starts a long prefill as the first coding tokens arrive. It records chat speed, prefill time to first token and the p95 and maximum time between streamed token batches. `--tokens` sets coding and sampled output length. `--concurrent-tokens` sets concurrent output length. Long retrieval uses natural stopping with a separate `--long-output-tokens` budget (default 1,024). Use `--fixed-long --long-output-tokens 256` to test fixed length. That budget can expire before the answer starts. `--prefill-tokens` and `--long-tokens` select input lengths.

Decode rate uses token counts at timed stream boundaries. Concurrency measures aggregate output tokens divided by whole-batch wall time. Prefill is prompt tokens divided by time to first token. Step times are client estimates. Missing or inconsistent counters yield null estimates. The harness excludes failed retrieval and flagged repetition from summaries and exits unsuccessfully after saving those rounds. It reports Student-t intervals for 2–31 valid repeats. Fixed-length generation ignores EOS for timing. To test coding with natural stopping, use the separate SQL checks. Each generated SELECT must return the expected rows on two in-memory SQLite fixtures. The checker restricts table access, functions and execution steps. Truncation, repeated output and incorrect results fail the check.

```bash
python3 -m scripts.check_quality --out quality.json
python3 scripts/summarize_runs.py runs.json
python3 scripts/summarize_runs.py docs/results/2026-12-12-gb10.json.gz
```

Use `--no-warmup` for a single context-capacity check, for example `--runs 1 --no-warmup --workloads long --long-tokens 261120 --long-output-tokens 1024`. This reserves the full 262,144-token context. Use distinct seeds when repeating long tests on the same server to avoid prefix-cache hits.

## Repository Layout

```text
.
├── Dockerfile                                    # Optional pre-patched image on top of pinned vLLM
├── serve.sh                                      # Single-Spark launcher with profile presets
├── mods/
│   ├── inkling2-dflash2/                         # DFlash2 adapter for Inkling 2 Mini loop captures
│   └── inkling2-perf-opt/                        # Env-configurable Humming SM12x quantization & tuning
├── docs/
│   ├── VALIDATION.md                             # Current GB10 validation and archived measurements
│   ├── LONG_GENERATIONS.md                      # Answer timing, draft acceptance and GPU profile
│   ├── inkling-2-mini-tps-comparison.png         # TPS progression chart across major experiments
│   ├── inkling-2-mini-optimization-benchmarks.md # Full 17-config sweep & CUDA kernel profile
│   └── inkling-2-mini-spark-findings.html        # Interactive HTML benchmark report
├── scripts/
│   ├── bench_5x.py                               # Streaming statistical benchmark suite
│   ├── bench_generation.py                       # Natural stops and 128-token decode windows
│   ├── check_quality.py                          # EOS-enabled SQL task checks
│   ├── summarize_profile.py                      # CUDA kernel time with overlap accounted for
│   ├── summarize_runs.py                         # Markdown timing tables from JSON or JSON.gz
│   └── plot_benchmarks.py                        # Historical and current charts from recorded benchmarks
└── tests/
    ├── test_bench.py                             # Benchmark timing, metrics and quality gates
    ├── test_generation.py                        # Acceptance windows and visible-answer timing
    ├── test_results.py                           # Archive integrity and summary calculations
    ├── test_quality.py                           # SQL fixture and permission checks
    ├── test_pinned_image.sh                      # Optional offline patch integration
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
python3 -m unittest discover -s tests
```

The optional `./tests/test_pinned_image.sh` checks both patches twice against a locally cached copy of the upstream image. It requires Docker and uses no GPU.

To enable the tracked `pre-push` hook (runs `ruff check .` plus shell/Python syntax checks before every push):

```bash
git config core.hooksPath .githooks
```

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

## Optimization Profiles & Benchmarks

**Recommended default:** `./serve.sh nvfp4` (7 DFlash2 proposals, 2,048 batched-token budget, BF16 KV cache). For faster restarts on hosts with spare RAM, opt into `--safetensors-load-strategy eager` with `--cache-dir`; for interactive long coding requests, consider a per-request `thinking_token_budget` of 512.

> **Profile migration:** Use `tuned` to reproduce the earlier `lossless` settings (native target weights with modified coda activation math and GB10-tuned MoE schedules). The current `lossless` profile leaves the target path untouched and quantizes only the draft. Rebuild older pre-patched images before switching profiles, and verify output agreement on your workload.

### Summary of November & December 2026 Experiments

Two benchmark campaigns on a single NVIDIA DGX Spark (GB10, SM 12.1, 119 GiB unified memory, 262K max context) established the profiles and runtime defaults:

1. **November 2026 — Profile discovery and kernel tuning:** A 17-configuration sweep, a 12-iteration MXFP8 CUDA kernel profile (43.9 ms/step, 98.9% GPU busy), and standalone GB10 microbenchmarks identified the `lossless`, `tuned`, `mxfp8`, and `nvfp4` profiles and tuned Humming W4A4/MXFP8 MoE and DFlash2 schedules. A 5-repeat sweep (`n = 5`, mean ± 95% CI) showed steady progression from the unoptimized `dflash2` baseline (`56.5 tok/s` coding, `59.8 ms/step`) to `tuned` (`64.7 tok/s`), `mxfp8` (`73.4 tok/s`), and `nvfp4` (`74.3 tok/s` coding, `76.1 tok/s` sampled, `194.4 tok/s` 8-way, `60.3 tok/s` at 41K context, `41.7 ms/step`, and `17.58 GiB` model footprint).
2. **December 2026 — Validation, serving knobs, long generations, and NVFP4 profiling:** Re-tested on the same pinned image and weights with a newer driver (`580.196.07`), `--gpu-memory-utilization 0.60`, `--max-num-seqs 8`, deterministic inputs, corrected stream-boundary timing, and archived JSON results. Because the driver, memory budget, and timing harness changed, raw numbers from November and December should be read within their own campaign rather than compared directly.

Key findings across the December validation and follow-ups:

- **No regression vs. November mods:** Under the corrected harness, current mods matched commit `3260005` within noise (`70.97 ± 0.27` vs. `71.14 ± 0.26 tok/s` on 512-token coding with 24/24 identical greedy outputs; `121.9` vs. `122.8` at 4-req; `186.1` vs. `187.4` at 8-req).
- **Draft-only `lossless` vs. draft head precision:** Quantizing only the draft (`lossless`) averaged `62.41 ± 8.50 tok/s` vs. `57.01 ± 1.01 tok/s` for `dflash2` over two 512-token coding rounds (+9.5%, overlapping CI at `n = 2`) with 4/4 greedy token matches. December only ran the coding check for `lossless`; in the November sweep (`exp2_dflash2_quant`), draft-only quantization also lifted sampled decode (+6.5%, `50.9 → 54.2 tok/s`), 4-req concurrency (+6.3%, `107.9 → 114.7 tok/s`), and 41K decode (+9.2%, `47.0 → 51.4 tok/s`), while leaving 8-req concurrency and 32K prefill essentially unchanged. Keeping the NVFP4 draft head beat MXFP8 (`head8`) on 8-way concurrency (`284–287` vs. `265 tok/s`) with tighter sampled variance.
- **Keep 7 DFlash2 proposals:** Shorter blocks (`k = 3, 5`) cut step latency (`33.3–38.5 ms` vs. `42.4–42.8 ms`) but lost too many accepted tokens per step. Longer blocks (`k = 8, 11, 15`) on 4,096-token budgeted coding never beat the `k = 7` controls (`115.4` / `112.3 tok/s`): `k = 8` was close (`111.7 tok/s`), while `k = 11` (`105.3 tok/s`) and `k = 15` (`91.0 tok/s`, 0.7% acceptance at position 15) slowed down, triggered repetition flags, and each failed 1/4 SQL checks.
- **Long coding generations (`thinking_token_budget`):** On 4,096-token coding tasks, the unbudgeted model was still reasoning past token 512 on all four original prompts and emitted visible code on only 2/6 tasks. Opting into a per-request `thinking_token_budget` of `512` produced visible code on **6/6** tasks (median `7.6 s` to first answer, `3/6` natural stops, `4/4` SQL passes vs. `3/4` unbudgeted) and saved `22.3 s` (38.5%) on an 8,192-token Python task. Because it changes answers, it remains opt-in.
- **Serving & long-context knobs:** Eager loading with persistent caches cut `/health` readiness from **130 s to 41 s** (weight load `97.1 s → 8.8 s`) at higher transient host RAM (sampled up to `38.2 GiB`). Raising `--max-num-batched-tokens` to `4096` cut KV capacity 24% and nearly doubled active-chat pauses (`628–674 ms → 1,165 ms` p95), so `2048` remains the default. FP8 KV cache expanded capacity +58% (`1.05M → 1.66M` tokens) and sped up 261K decode by +41.5% (`37.7 → 53.4 tok/s`, 12/12 labels retrieved across 40K–261K), but added +7.1% (`+10.6 s`) to 261K TTFT and altered output hashes; BF16 KV remains the general default.
- **NVFP4 kernel bottleneck:** A 12-step NVFP4 GPU trace (`44.06 ms/step`, 98.9% GPU busy) showed expert GEMMs account for **65.4%** of step time (`28.80 ms/step`: W4A4 `w13` `17.47 ms`, `w2` `8.58 ms`, W4A16 coda `2.75 ms`), making small-batch `w13` tile tuning the primary remaining optimization target.
- **Accuracy & distribution drift vs. `lossless`:** Across 2,683 tasks (`HumanEval+`, `MBPP+`, `CRUXEval-O/I`, `IFEval`; `temperature=0`, `reasoning_effort=none`, `thinking_budget=128`) and 6,300 teacher-forced KL token positions, `tuned` matched/edged `lossless` (`78.70%` vs. `78.00%` macro, `KL = 0.00029`, `99.56%` top-1 agreement) and `mxfp8` stayed accuracy-neutral (`78.02%` macro, `+0.02 pp`, `KL = 0.00928`, `+0.057%` PPL, all McNemar `p >= 0.29`). `nvfp4` delivered the highest eval throughput (`406.6 tok/s`, `+13.9%`) with `-0.45 pp` macro overall (`KL = 0.01847`, `+0.925%` PPL), remaining flat on `MBPP+`, `CRUXEval-O/I`, and `IFEval` while showing a `-3.66 pp` drop on `HumanEval+` (`p = 0.0313`). On a full default-reasoning `HumanEval+` follow-up (`reasoning_effort=0.9`, unbudgeted, `max_tokens=16384`), that gap vanished: `nvfp4` recovered to **`89.63%`** (`-0.61 pp`, `p = 1.0000`, `94.51%` base) at **+20.3%** aggregate throughput (`468.7` vs. `389.5 tok/s`), with all profiles statistically indistinguishable (`p >= 0.73`).

![512-token coding and sampled decode throughput on the DGX Spark (December validation)](docs/inkling-2-mini-gb10-decode.png)

#### Historical November 5-Run Profile Comparison

Controlled single-DGX-Spark sweep before the December harness corrections (**mean ± 95% CI, `n = 5` runs per benchmark**, `--gpu-memory-utilization 0.80`; older `dspark` observations have no 5-run intervals):

![Inkling 2 Mini single-DGX-Spark TPS comparison across major November experiments](docs/inkling-2-mini-tps-comparison.png)

| Profile | Precision | Coding (tok/s) | Mean Step | Sampled (tok/s) | 4-req (tok/s) | 8-req (tok/s) | Prefill 32K (tok/s) | Decode 41K (tok/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dspark` | Native weights | ~36.1 | — | — | 74.7 | — | — | — | Stock bundled DSpark speculator (no mods); pair with `nvfp4`/`mxfp8` via `--speculator dspark` |
| `dflash2` | Native weights | 56.5 ± 0.4 | 59.8 ms | 51.9 ± 1.8 | 96.9 ± 7.7 | 156.3 ± 2.8 | 2,749 ± 203 | 44.4 ± 1.8 | Unoptimized pinned DFlash2 baseline |
| `tuned` | Native weights | 64.7 ± 0.9 | 52.8 ms | 61.3 ± 3.1 | 105.7 ± 8.0 | 168.4 ± 3.8 | 3,261 ± 39 | 49.9 ± 2.3 | Native target weights + GB10-tuned Humming W4A4/MXFP8 MoE & DFlash2 kernels (former `lossless`) |
| `mxfp8` | Quantized | 73.4 ± 0.7 | 46.6 ms | 71.4 ± 4.2 | 119.8 ± 2.9 | 177.4 ± 12.9 | 3,222 ± 29 | 54.0 ± 2.8 | 8-bit target dense/head/coda + GB10-tuned Humming kernels |
| `nvfp4` | Quantized | **74.3 ± 2.0** | **41.7 ms** | **76.1 ± 3.0** | **133.0 ± 9.2** | **194.4 ± 8.6** | **3,283 ± 20** | **60.3 ± 1.3** | Highest observed means; smallest measured footprint (17.58 GiB, 1.508M KV tok) |

#### Accuracy & Distribution-Drift Comparison (December 2026)

Controlled comparison against `lossless` across all 2,683 tasks in the starter accuracy suite (`temperature=0`, `reasoning_effort=none`, `thinking_budget=128`, `--max-num-seqs 16`, concurrency 16) plus teacher-forced top-20 prompt logprobs over 6,300 token positions (64 multi-domain probes). See the [Accuracy & Distribution-Drift Report](docs/ACCURACY.md) for Wilson 95% CIs, paired flip tables, and exact McNemar p-values.

| Profile | HumanEval+ (164) | MBPP+ (378) | CRUXEval-O (800) | CRUXEval-I (800) | IFEval Strict (541) | Macro Avg (Δ) | Mean KL | Top-1 Agree | ΔPPL % | Agg Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless` | 89.02% | 75.93% | 72.00% | 70.62% | 82.44% | 78.00% (base) | 0 | 100% | 0% | 356.9 |
| `tuned` | **89.63%** | 75.93% | **73.88%** | **71.62%** | 82.44% | **78.70%** (+0.70 pp) | 0.00029 | 99.56% | +0.033% | 367.3 (+2.9%) |
| `mxfp8` | 86.59% | **76.72%** | 72.12% | 71.12% | **83.55%** | 78.02% (+0.02 pp) | 0.00928 | 97.16% | +0.057% | 381.8 (+7.0%) |
| `nvfp4` | 85.37%\* | 75.93% | 73.12% | 70.38% | 82.99% | 77.56% (-0.45 pp) | 0.01847 | 95.84% | +0.925% | **406.6** (+13.9%) |

\* *Under `thinking_budget=128`, `nvfp4` on `HumanEval+` (`-3.66 pp`, 6 regressions / 0 improvements, exact McNemar `p = 0.0313`) was the only statistically significant (`p < 0.05`) single-benchmark drop vs. `lossless`. In a follow-up `HumanEval+` sweep at **default reasoning effort (`0.9`, unbudgeted, `max_tokens=16384`)**, that drop disappeared and all four profiles were statistically indistinguishable (`p >= 0.73`):*

| Profile (Default Reasoning `0.9`) | HumanEval (base) | HumanEval+ (plus) | Δ plus | McNemar p | Mean Tok | Truncated (16K) | Agg Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless` | 93.29% (153/164) | 90.24% (148/164) | — | — | 1,990.1 | 10 (6.1%) | 389.5 |
| `tuned` | 93.90% (154/164) | **90.24%** (148/164) | 0.00 pp | 1.0000 | 1,909.2 | 10 (6.1%) | 427.6 (+9.8%) |
| `mxfp8` | 93.90% (154/164) | 89.02% (146/164) | -1.22 pp | 0.7266 | 1,853.9 | 10 (6.1%) | 456.8 (+17.3%) |
| `nvfp4` | **94.51%** (155/164) | 89.63% (147/164) | -0.61 pp | 1.0000 | 1,853.1 | 9 (5.5%) | **468.7** (+20.3%) |

### Detailed Reports & Archived Runs

| Topic | Report & Key Sections | Raw Archive |
| --- | --- | --- |
| **November profile sweep & MXFP8 kernel profile** | [Optimization Benchmarks](docs/inkling-2-mini-optimization-benchmarks.md) ([17-config sweep](docs/inkling-2-mini-optimization-benchmarks.md#1-end-to-end-controlled-benchmark-sweep-17-configurations), [MXFP8 CUDA trace](docs/inkling-2-mini-optimization-benchmarks.md#2-12-iteration-pytorchcuda-kernel-profile-exp6_mxfp8_all), [quality checks](docs/inkling-2-mini-optimization-benchmarks.md#5-quality--functional-verification), [5-run CI sweep](docs/inkling-2-mini-optimization-benchmarks.md#8-gb10-humming-kernel-tuning-ab-sweep-zero-extra-target-quantization)) · [Interactive HTML Report](docs/inkling-2-mini-spark-findings.html) | — *(summary in report)* |
| **December GB10 validation** | [Validation Report](docs/VALIDATION.md) ([short draft-length & concurrency](docs/VALIDATION.md#draft-length), [draft-only & draft head](docs/VALIDATION.md#draft-only-profile-and-draft-head), [prefill & chat latency](docs/VALIDATION.md#prefill-and-active-chat-latency), [startup](docs/VALIDATION.md#startup), [long-context BF16 vs. FP8 KV](docs/VALIDATION.md#long-context-and-retrieval)) | [`2026-12-12-gb10.json.gz`](docs/results/2026-12-12-gb10.json.gz) |
| **Long coding generations & NVFP4 GPU trace** | [Long Generations Report](docs/LONG_GENERATIONS.md) ([request settings](docs/LONG_GENERATIONS.md#request-settings), [answer timing & 8K comparison](docs/LONG_GENERATIONS.md#what-the-user-sees), [acceptance windows](docs/LONG_GENERATIONS.md#where-the-speed-changes), [matched mod check](docs/LONG_GENERATIONS.md#matched-comparison-with-the-previous-code), [NVFP4 GPU profile](docs/LONG_GENERATIONS.md#gpu-profile)) | [`2026-12-12-long-generation.json.gz`](docs/results/2026-12-12-long-generation.json.gz)<br>[`2026-12-12-nvfp4-kernels.json.gz`](docs/results/2026-12-12-nvfp4-kernels.json.gz) |
| **Extended DFlash2 draft lengths (7–15 proposals)** | [Draft Lengths Report](docs/DRAFT_LENGTHS.md) ([long-generation speed](docs/DRAFT_LENGTHS.md#matched-long-generation-results), [per-position acceptance](docs/DRAFT_LENGTHS.md#did-the-extra-positions-work), [SQL & output checks](docs/DRAFT_LENGTHS.md#output-checks)) | [`2026-12-13-draft-lengths.json.gz`](docs/results/2026-12-13-draft-lengths.json.gz) |
| **Accuracy & distribution drift (`lossless` vs. quantized)** | [Accuracy & Distribution-Drift Report](docs/ACCURACY.md) ([benchmark accuracy](docs/ACCURACY.md#1-benchmark-accuracy-vs-baseline), [paired flips & McNemar](docs/ACCURACY.md#2-paired-flips--exact-mcnemar-significance), [KL/JSD/PPL drift](docs/ACCURACY.md#3-teacher-forced-distribution-drift-vs-baseline-kl--jsd--top-k--ppl), [default-reasoning HumanEval+](docs/ACCURACY.md#5-humaneval-follow-up-default-reasoning-effort-09-unbudgeted)) | [`2026-12-14-accuracy-budget128.json.gz`](docs/results/2026-12-14-accuracy-budget128.json.gz)<br>[`2026-12-14-humaneval-default-reasoning.json.gz`](docs/results/2026-12-14-humaneval-default-reasoning.json.gz) |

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

### Reproducing the Accuracy & KL-Divergence Sweep

Install the `uv`-managed evaluation environment (`evalplus`, `datasets`, `instruction-following-eval`) and run the sequential profile sweep across `lossless`, `tuned`, `mxfp8`, and `nvfp4`:

```bash
uv sync
./scripts/run_eval_sweep.sh --out-root eval_results/budget128 lossless tuned mxfp8 nvfp4
```

To compare already-collected runs or evaluate against a running server manually:

```bash
uv run python -m scripts.eval_accuracy --label nvfp4 --out-dir eval_results/budget128/nvfp4 \
    --reasoning-effort none --thinking-budget 128 --concurrency 16
python3 -m scripts.compare_eval --baseline eval_results/budget128/lossless \
    --candidates eval_results/budget128/tuned eval_results/budget128/mxfp8 eval_results/budget128/nvfp4
```

## Repository Layout

```text
.
├── Dockerfile                                    # Optional pre-patched image on top of pinned vLLM
├── pyproject.toml                                # uv-managed environment for accuracy & KL evals
├── serve.sh                                      # Single-Spark launcher with profile presets
├── mods/
│   ├── inkling2-dflash2/                         # DFlash2 adapter for Inkling 2 Mini loop captures
│   └── inkling2-perf-opt/                        # Env-configurable Humming SM12x quantization & tuning
├── docs/
│   ├── ACCURACY.md                               # HumanEval+/MBPP+/CRUXEval/IFEval accuracy & KL drift report
│   ├── VALIDATION.md                             # December GB10 validation and serving-knob checks
│   ├── LONG_GENERATIONS.md                       # 4K/8K coding timing, draft acceptance, and NVFP4 GPU profile
│   ├── DRAFT_LENGTHS.md                          # Extended DFlash2 sweep (7–15 proposals)
│   ├── inkling-2-mini-optimization-benchmarks.md # November 17-config sweep, 5-run CI & MXFP8 kernel profile
│   ├── inkling-2-mini-spark-findings.html        # Interactive HTML benchmark report
│   ├── inkling-2-mini-tps-comparison.png         # November TPS progression chart across major experiments
│   └── results/                                  # Archived December JSON.gz benchmark, accuracy & kernel trace runs
├── scripts/
│   ├── bench_5x.py                               # Streaming statistical benchmark suite
│   ├── bench_generation.py                       # Natural stops and 128-token decode windows
│   ├── check_quality.py                          # EOS-enabled SQL task checks
│   ├── eval_accuracy.py                          # HumanEval+, MBPP+, CRUXEval-O/I, IFEval & KL probe runner
│   ├── eval_metrics.py                           # Pure-stdlib Wilson CI, exact McNemar, KL/JSD & graders
│   ├── compare_eval.py                           # Markdown & JSON accuracy/drift comparator across profiles
│   ├── run_eval_sweep.sh                         # Sequential serve.sh profile sweep & report orchestrator
│   ├── summarize_profile.py                      # CUDA kernel time with overlap accounted for
│   ├── summarize_runs.py                         # Markdown timing tables from JSON or JSON.gz
│   └── plot_benchmarks.py                        # Historical and current charts from recorded benchmarks
└── tests/
    ├── test_bench.py                             # Benchmark timing, metrics and quality gates
    ├── test_eval.py                              # Accuracy stats, KL/JSD, CRUXEval grader & report tests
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

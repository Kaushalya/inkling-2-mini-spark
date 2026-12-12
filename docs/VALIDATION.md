# Inkling 2 Mini on one DGX Spark

December 12, 2026 · NVIDIA GB10 · driver 580.196.07 · vLLM `0.1.dev25855+g7cb5dae22.cu130`

**Keep the NVFP4 profile with seven DFlash2 proposals.** Shortening the block reduced time per verification step, but reduced the number of tokens accepted per step enough to lose throughput. Use `lossless` for the stock target path with a quantized draft. Use `tuned` for the former profile that changes coda activation precision and MoE scheduling.

The [November sweep](inkling-2-mini-optimization-benchmarks.md) is historical. This recheck uses different timing boundaries, a newer driver, a smaller memory allocation and deterministic inputs. The two sets of results should be read separately.

The charts use means and 95% Student-t intervals for repeated workloads, following the November format. The tables below use medians where indicated. Each startup and long-context bar represents one observation.

The [long-generation follow-up](LONG_GENERATIONS.md) compares the previous and current code at identical output lengths. It tracks visible answers separately from reasoning up to 8,192 output tokens and includes a CUDA trace.

## Draft length

![Short coding and concurrent throughput for ten NVFP4 runs in launch order](inkling-2-mini-gb10-short.png)

Each row is a fresh server. Rates are medians of six measured rounds after warmup, in tokens/s. Each coding round used four greedy requests of 96 output tokens each. Concurrent requests generated 64 tokens each. Their aggregate rate includes prefill and the slowest response. The p95 column uses the nearest rank over the 48 individual eight-way request durations. The small sample makes this a preliminary latency estimate.

| Run | Proposals | Coding | 4 requests | 8 requests | p95 at 8 (s) | Tokens per step | Step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k7a | 7 | 112.27 | 186.81 | 276.54 | 2.67 | 4.66 | 42.37 |
| k5 | 5 | 101.32 | 164.73 | 258.63 | 2.06 | 3.87 | 38.52 |
| k7b | 7 | 111.98 | 188.34 | 276.72 | 1.95 | 4.66 | 42.48 |
| k3 | 3 | 94.26 | 169.98 | 248.48 | 2.08 | 3.14 | 33.27 |
| k7c | 7 | 111.31 | 180.92 | 286.52 | 1.84 | 4.66 | 42.78 |

For seven proposals the coding acceptance rates by position were 81.7%, 70.7%, 59.8%, 52.4%, 39.0%, 34.1% and 28.0%. Even the last two positions contributed about 0.62 tokens per step. Both shorter blocks changed the PostgreSQL token hash. Each block length produced repeatable greedy hashes on these prompts.

Tokens per step means one anchor plus accepted tokens divided by draft steps. Speculative counters can include accepted tokens past the requested length in the final block. The step time is the sum of sequential client decode times divided by draft steps, reported only when the counts agree within that bound. This is an estimate. The server did not directly time each GPU verification or count distinct experts.

## Draft-only profile and draft head

![Mean coding and sampled decode rates for 512-token outputs](inkling-2-mini-gb10-decode.png)

The adapter-only `dflash2` reference averaged 57.01 tok/s over two 512-token coding rounds. The new `lossless` profile averaged 62.41 tok/s (+9.5%). Generated token IDs matched on all eight comparisons across the same four prompts. This is limited evidence of agreement. Even a change confined to the draft can alter verification shapes and floating-point results. The former `lossless` profile is now `tuned` and has no such equivalence claim.

The draft-head comparison held the NVFP4 target, MXFP8 draft backbone and seven proposals fixed. Columns show median tokens/s over six short rounds or two 512-token rounds. The 512-token sampled test used three prompts per round at temperature 0.6.

| Run | Draft head | Coding 96 | 4 × 64 | 8 × 64 | Coding 512 | Sampled 512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| k7c | NVFP4 | 111.31 | 180.92 | 286.52 | 73.56 | 77.08 |
| head8 | MXFP8 | 108.03 | 181.31 | 265.25 | 72.72 | 78.60 |
| k7d | NVFP4 | 111.29 | 185.75 | 284.15 | 73.30 | 76.78 |

On 512-token coding, the MXFP8 head increased the estimated tokens per step from about 3.10 to 3.14, while step time rose from 42.32 to 43.36 ms versus k7c. Its two sampled rounds ranged from 74.45 to 82.75 tok/s. That spread and the eight-way slowdown make the sampled mean insufficient reason to switch. Longer completions had lower acceptance than the 96-token screen. Rates from those lengths are not interchangeable.

All four 512-token greedy tasks matched between the two draft heads and across repeats. All four differed from the adapter-only reference. The separate [SQL checks](../scripts/check_quality.py) exercise generated SELECT statements with natural EOS on two datasets per task. With the MXFP8 draft head and a 256-token cap, two passed and two hit the limit. The NVFP4 head with a 1,024-token cap passed all four in k7d, stopping at 163, 261, 430 and 231 tokens. Different caps prevent attributing the outcome to head precision.

## Prefill and active chat latency

![Isolated prefill throughput and pauses in an overlapping chat](inkling-2-mini-gb10-prefill.png)

The control server scheduled up to 2,048 tokens per step. The candidate used `--max-num-batched-tokens 4096`. Each server ran three isolated 32,768-token prefills and two mixed rounds after warmup. In the mixed test, the client submitted a 32,768-token prompt after the first generated token of a 256-token chat. The gap columns are medians of per-chat p95 and maximum intervals between token-bearing stream events. Speculation delivers tokens in batches.

| Run | Budget | Isolated prefill (tok/s) | Mixed prefill TTFT (s) | Active chat (tok/s) | p95 gap (ms) | Max gap (ms) | KV tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k7d | 2,048 | 3,240 | 10.42 | 21.33 | 674 | 713 | 1,054,887 |
| pf4096 | 4,096 | 3,473 | 9.66 | 20.88 | 1,165 | 1,310 | 797,268 |
| k7e | 2,048 | 3,490 | 9.70 | 22.88 | 628 | 655 | 1,054,887 |

The apparent 7.2% prefill gain over k7d disappeared against k7e. The 4,096 budget also cut KV capacity by 24% and increased chat stalls against both controls. Keep the default. A separate loader test ran between pf4096 and k7e. Short coding speed rose from 111.29 to 118.86 tok/s across the two controls, so the run order matters.

## Startup

![Weight and model loading times alongside time to server readiness](inkling-2-mini-gb10-startup.png)

**Use eager loading on this Spark when there is enough free host memory.** All three NVFP4 launches below used the same persistent cache, local EXT4 storage, eight sequences and 0.60 GPU memory utilization. Only the middle launch omitted `--safetensors-load-strategy eager`. Ready time starts before invoking the launcher and ends at the first successful `/health` poll, sampled about every four seconds. It excludes the first inference and any later just-in-time compilation.

| Run | Loader | First weight load (s) | Model load (s) | Ready (s) | Sampled peak anonymous memory (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| k7d | eager | 8.76 | 14.17 | 41 | 31.4 |
| mmap | default | 97.14 | 102.22 | 130 | 16.4 |
| k7e | eager | 8.85 | 14.11 | 41 | 21.1 |

The 89 seconds saved came mostly from loading weights. Persistent caches were enabled in both cases, so this does not isolate their contribution. Across the earlier eager trials, sampled host anonymous memory reached 38.2 GiB. The launcher leaves eager loading opt-in. Only one default-loader NVFP4 run was measured.

## Long context and retrieval

![BF16 and FP8 decode speed and total request time on four matched prompts](inkling-2-mini-gb10-context.png)

The initial 40,960-token test asked for “secret verification codes”. Both 256-token runs failed. Replaying the same prompt and output hashes confirmed two explicit refusals. Replacing them with public exhibit labels removed that ambiguity. At 256 tokens the two public-label requests still scored 0/3. On replay both had an empty final answer, and with natural stopping and a 1,024-token budget both returned all three labels at 501 and 536 tokens. These follow-ups could reuse cached prefixes and are diagnostic only.

The initial 131,072- and 261,888-token requests also used the entire 256-token output budget for reasoning. All six failed rounds remain in the archive and are excluded from throughput summaries. The default long workload now keeps reasoning separate, allows natural stopping, and requires a complete final answer containing all three case-sensitive labels. For the near-full test we reduced the input to 261,120 tokens to leave room for that answer.

The fresh-server checks below used the same uncached templated inputs for both KV formats, with the NVFP4 target and seven proposals. Times are in seconds. Decode includes reasoning and excludes time to first token. These are individual observations with variable response lengths.

| Input | KV | Output tokens | Labels | First token (s) | Decode (tok/s) | Total (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 40,960 A | BF16 | 631 | 3/3 | 12.83 | 66.68 | 22.28 |
| 40,960 A | FP8 | 549 | 3/3 | 13.72 | 71.97 | 21.34 |
| 40,960 B | BF16 | 520 | 3/3 | 12.85 | 62.04 | 21.21 |
| 40,960 B | FP8 | 557 | 3/3 | 13.74 | 71.64 | 21.50 |
| 131,072 | BF16 | 476 | 3/3 | 54.83 | 49.36 | 64.46 |
| 131,072 | FP8 | 620 | 3/3 | 58.13 | 59.02 | 68.62 |
| 261,120 | BF16 | 525 | 3/3 | 149.07 | 37.73 | 162.97 |
| 261,120 | FP8 | 723 | 3/3 | 159.65 | 53.36 | 173.18 |

FP8 KV (`-- --kv-cache-dtype fp8`) increased reported capacity from 1,053,181 to 1,662,872 tokens (+58%). At 261,120 input tokens it decoded 41% faster, but added 10.58 seconds to first token. At those rates an equal-length answer would need about 1,363 decode tokens to offset that extra prefill time, more than the 1,024 tokens left in this request. The actual FP8 response was also longer. All four token hashes changed. Both formats retrieved all 12 labels.

**Keep BF16 KV for general use.** FP8 is worth testing for high cache occupancy or repeated long decodes on cached prefixes. This comparison used one server per format and a single request at each of the two longest lengths. A concurrent near-full-context soak and a matched fixed-length decode comparison remain open. No configuration has been qualified for a specific number of full-length concurrent users.

## How to reproduce

Run `python3 scripts/plot_benchmarks.py` with Pillow installed to regenerate the five charts from the archive and the historical comparison from the November summary. This step needs no model server or GPU.

The [compressed results](results/2026-12-12-gb10.json.gz) include server arguments, pinned image and revisions, log-derived load times, periodic memory and GPU readings, individual request timings, hashes, counter snapshots and the SQL outcomes. `servers` lists launches in order. `configs` contains measurements, each linked to its `server`. `sql` contains the separate EOS-enabled checks. Raw generated answers and local cache paths are omitted. Use `python3 scripts/summarize_runs.py docs/results/2026-12-12-gb10.json.gz` to regenerate the timing table, including invalid-round counts. A missing measurement is shown as a dash.

Start one server at a time with both checkpoints cached. The example matches the seven-proposal control. Set a different label and restart before each comparison.

```bash
./serve.sh nvfp4 --host 127.0.0.1 --gpu-memory-utilization 0.60 \
    --cache-dir "$HOME/.cache/inkling-gb10" -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -- --max-num-seqs 8 --safetensors-load-strategy eager
```

In another terminal, run only the workloads being compared.

```bash
run_inkling_benchmark() { python3 scripts/bench_5x.py --out measured.json "$@"; }
run_inkling_benchmark --label k7 --runs 6 --tokens 96 --concurrent-tokens 64 --workloads coding c4 c8
run_inkling_benchmark --label k7-mixed --runs 2 --tokens 256 --workloads mixed
run_inkling_benchmark --label k7-pf --runs 3 --workloads prefill
run_inkling_benchmark --label k7-full --runs 2 --tokens 512 --workloads coding sampled
python3 -m scripts.check_quality --out quality.json
run_inkling_benchmark --label k7-long --runs 2 --no-warmup --workloads long
for n in 131072 261120; do
    seed=$n
    if [ "$n" = 261120 ]; then seed=261888; fi
    run_inkling_benchmark --label "k7-$n" --runs 1 --no-warmup --seed "$seed" --long-tokens "$n" --workloads long
done
```

Change one setting per trial. Put `--draft-tokens 5`, `--draft-tokens 3` or `-e INKLING2_OPT_DFLASH_LMHEAD=mxfp8` before the `--` separator. Put `--max-num-batched-tokens 4096` or `--kv-cache-dtype fp8` after it. For the natural-stop long-context comparisons, start a fresh server and run only the last three long workloads in order. For the loader comparison, remove `--safetensors-load-strategy eager`. The `dflash2` and `lossless` reference runs also used the default loader and only the two-round 512-token coding workload.

### Measurement limits

- One GB10, performance CPU governor, no competing compute job. Each launch used a shared compilation cache and a 262,144-token model limit. The watchdog sampled summed compute-process GPU residency plus container anonymous memory about every four seconds against a 97 GiB limit. It can miss brief peaks. The reported KV pool size is a capacity estimate.
- A local 1 GiB device copy measured 217.64 GB/s counting both reads and writes. A 4,096-square BF16 GEMM measured 71.93 TFLOP/s. As a sensitivity estimate, streaming one fewer 4.48 MB expert on each of 48 visits removes about 215 MB of logical traffic, or about 1 ms at that copy rate. At 3.1 tokens per step, 85 tok/s would require 36.5 ms per step. These estimates do not measure actual cache reuse, hardware DRAM traffic or a throughput ceiling.
- The timing harness uses one warmup round unless explicitly skipped. Repeated coding prompts can reuse prefixes. Long prompts are token-counted after templating and checked for cache hits. Single-request decode starts at the first positive cumulative token count and ends at the last increase. A stream event may include multiple speculative tokens. A fixed output budget deliberately ignores EOS. Repetition and retrieval failures are excluded from timing summaries.
- Instrumentation evolved during the run. Early records omit some optional cache or step fields. The reference predates the allowance for final-block truncation. The hashes and timings for the original 40,960-token prompts are archived under `k7a-legacy`. The harness now uses public labels. No November timings enter the archive.

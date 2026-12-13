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

For seven proposals the coding acceptance rates by position were 81.7%, 70.7%, 59.8%, 52.4%, 39.0%, 34.1% and 28.0%. Even the last two positions contributed about 0.62 tokens per step. Both shorter blocks changed the PostgreSQL token hash while matching each other token-for-token on all four tasks. Each block length produced repeatable greedy hashes on these prompts. The `k7a` eight-way p95 spike (2.67 s) came from the fourth measured round (2.78 s batch wall time vs. 1.71–1.92 s in the other five rounds), where all eight requests saw about 1.39 s TTFT. The [long-generation follow-up](LONG_GENERATIONS.md) confirms that all four seven-proposal coding tasks were still reasoning past 512 tokens (and `k5`/`k3` matched `k7` on three of the four 96-token prompts, though the archive does not directly confirm reasoning-only output for their divergent PostgreSQL prompt); the follow-up re-tested five proposals at 4,096 tokens with a thinking budget, while three proposals were not tested past this short screen.

Tokens per step means one anchor plus accepted tokens divided by draft steps. Speculative counters can include accepted tokens past the requested length in the final block. The step time is the sum of sequential client decode times divided by draft steps, reported only when the counts agree within that bound. This is an estimate. The server did not directly time each GPU verification or count distinct experts.

## Draft-only profile and draft head

![Mean coding and sampled decode rates for 512-token outputs](inkling-2-mini-gb10-decode.png)

The adapter-only `dflash2` reference averaged 57.01 ± 1.01 tok/s over two 512-token coding rounds (mean ± 95% Student-t CI, `df = 1`). The new `lossless` profile averaged 62.41 ± 8.50 tok/s (+9.5%; individual rounds 61.74 and 63.08 tok/s). With only two rounds (`t = 12.71`), the 95% interval overlaps the baseline, so more repeats are needed to bound the speedup tightly. Generated token IDs matched on all four greedy prompts across both repeats (four unique prompt comparisons). This is limited evidence of agreement. Even a change confined to the draft can alter verification shapes and floating-point results. The former `lossless` profile is now `tuned` and has no such equivalence claim.

The draft-head comparison held the NVFP4 target, MXFP8 draft backbone and seven proposals fixed. Columns show median tokens/s over six short rounds or two 512-token rounds. The 512-token sampled test used three prompts per round at temperature 0.6.

| Run | Draft head | Coding 96 | 4 × 64 | 8 × 64 | Coding 512 | Sampled 512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| k7c | NVFP4 | 111.31 | 180.92 | 286.52 | 73.56 | 77.08 |
| head8 | MXFP8 | 108.03 | 181.31 | 265.25 | 72.72 | 78.60 |
| k7d | NVFP4 | 111.29 | 185.75 | 284.15 | 73.30 | 76.78 |

On 512-token coding, the MXFP8 head increased the estimated tokens per step from about 3.10 to 3.14, while step time rose from 42.32 ms (`k7c`) and 42.48 ms (`k7d`) to 43.36 ms. On the sampled workload, `k7c-full` and `k7d-full` produced identical token hashes across all six fixed-seed requests, whereas `head8-full` diverged on all six (expected under probabilistic draft rejection sampling) and ranged from 74.45 to 82.75 tok/s across its two rounds (±52.71 tok/s 95% CI). That spread and the eight-way slowdown make the sampled mean insufficient reason to switch. Longer completions had lower acceptance than the 96-token screen. Rates from those lengths are not interchangeable.

All four 512-token greedy tasks matched between the two draft heads and across repeats. All four differed from the adapter-only reference. The separate [SQL checks](../scripts/check_quality.py) exercise generated SELECT statements with natural EOS on two datasets per task. With the MXFP8 draft head and a 256-token cap, two passed (`totals` at 163 tokens and `running` at 231 tokens, matching `k7d` and `k7e` token-for-token) and two hit the limit. With a 1,024-token cap, the NVFP4 head passed all four in both `k7d` and `k7e`, stopping at 163, 261, 430 and 231 tokens with identical hashes. Different caps prevent attributing the two failures to head precision.

## Prefill and active chat latency

![Isolated prefill throughput and pauses in an overlapping chat](inkling-2-mini-gb10-prefill.png)

The control server scheduled up to 2,048 tokens per step. The candidate used `--max-num-batched-tokens 4096`. Each server ran three isolated 32,768-token prefills and two mixed rounds after warmup. In the mixed test, the client submitted a 32,768-token prompt after the first generated token of a 256-token chat. The gap columns are medians of per-chat p95 and maximum intervals between token-bearing stream events. Speculation delivers tokens in batches.

| Run | Budget | Isolated prefill (tok/s) | Mixed prefill TTFT (s) | Active chat (tok/s) | p95 gap (ms) | Max gap (ms) | KV tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k7d | 2,048 | 3,240 | 10.42 | 21.33 | 674 | 713 | 1,054,887 |
| pf4096 | 4,096 | 3,473 | 9.66 | 20.88 | 1,165 | 1,310 | 797,268 |
| k7e | 2,048 | 3,490 | 9.70 | 22.88 | 628 | 655 | 1,054,887 |

Between `pf4096` and the intervening `mmap` loader test, measured short-output throughput shifted by roughly 7%: short coding stayed at 111.29 tok/s (42.82 ms/step) in `k7d` and 110.90 tok/s (42.97 ms/step) in `pf4096`, then rose to 119.77 tok/s (39.75 ms/step) in `mmap` and 118.86 tok/s (40.04 ms/step) in `k7e` (with eight-way concurrent throughput rising from 284.15–288.71 to 302.18–303.38 tok/s), even though loaded SM clocks were no higher. That run-order shift leaves the isolated prefill effect uncertain rather than disproving the +7.2% gain over `k7d` (and +6.3% over `k7a-legacy` at 3,267 tok/s). Even so, the 4,096 budget cut KV capacity by 24% and nearly doubled active-chat pauses against both controls. **Keep the 2,048 default**; an adjacent A-B-A recheck without an intervening run would be needed to isolate the pure prefill effect.

## Startup

![Weight and model loading times alongside time to server readiness](inkling-2-mini-gb10-startup.png)

**Use eager loading on this Spark when there is enough free host memory.** All three NVFP4 launches below used the same persistent cache, local EXT4 storage, eight sequences and 0.60 GPU memory utilization. Only the middle launch omitted `--safetensors-load-strategy eager`. Ready time starts before invoking the launcher and ends at the first successful `/health` poll, sampled about every four seconds. It excludes the first inference and any later just-in-time compilation.

| Run | Loader | First weight load (s) | Model load (s) | Ready (s) | Sampled peak anonymous memory (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| k7d | eager | 8.76 | 14.17 | 41 | 31.4 |
| mmap | default | 97.14 | 102.22 | 130 | 16.4 |
| k7e | eager | 8.85 | 14.11 | 41 | 21.1 |

The 89 seconds saved came mostly from loading weights. Persistent caches were enabled in both cases, so this does not isolate their contribution, and the archive does not record host OS page-cache state between launches. Across the earlier eager trials, sampled host anonymous memory reached 38.2 GiB. Because the watchdog polls roughly every four seconds while eager weight loading finishes in ~8.8 seconds, it captures only a couple of samples during weight loading and could miss true peaks; the archive therefore cannot establish why the sampled peaks differed across identical eager launches (21.1 GiB in `k7e`, 31.4 GiB in `k7d`, up to 38.2 GiB earlier). The launcher leaves eager loading opt-in. Only one default-loader NVFP4 run was measured.

## Long context and retrieval

![BF16 and FP8 decode speed and total request time on four matched prompts](inkling-2-mini-gb10-context.png)

The initial 40,960-token test asked for “secret verification codes”. Both 256-token runs failed. Replaying the same prompt and output hashes confirmed two explicit refusals. Replacing them with public exhibit labels removed that ambiguity. At 256 tokens the two public-label requests still scored 0/3. On replay both had an empty final answer, and with natural stopping and a 1,024-token budget both returned all three labels at 501 and 536 tokens. These follow-ups could reuse cached prefixes and are diagnostic only.

The initial 131,072- and 261,888-token requests also used the entire 256-token output budget for reasoning. All six failed rounds remain in the archive and are excluded from throughput summaries. The default long workload now keeps reasoning separate, allows natural stopping, and requires a complete final answer containing all three case-sensitive labels. For the near-full test we reduced the input to 261,120 tokens to leave room for that answer.

The fresh-server checks below used the same uncached templated inputs for both KV formats, with the NVFP4 target and seven proposals. Times are in seconds. Decode includes reasoning and excludes time to first token. These are individual observations with variable response lengths.

| Input | KV | Output tokens | Labels | First token (s) | Decode (tok/s) | Tokens per step | Step (ms) | Total (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40,960 A | BF16 | 631 | 3/3 | 12.83 | 66.68 | 3.24 | 48.45 | 22.28 |
| 40,960 A | FP8 | 549 | 3/3 | 13.72 | 71.97 | 3.35 | 46.43 | 21.34 |
| 40,960 B | BF16 | 520 | 3/3 | 12.85 | 62.04 | 3.06 | 49.21 | 21.21 |
| 40,960 B | FP8 | 557 | 3/3 | 13.74 | 71.64 | 3.34 | 46.47 | 21.50 |
| 131,072 | BF16 | 476 | 3/3 | 54.83 | 49.36 | 3.09 | 62.48 | 64.46 |
| 131,072 | FP8 | 620 | 3/3 | 58.13 | 59.02 | 3.13 | 52.97 | 68.62 |
| 261,120 | BF16 | 525 | 3/3 | 149.07 | 37.73 | 3.09 | 81.70 | 162.97 |
| 261,120 | FP8 | 723 | 3/3 | 159.65 | 53.36 | 3.35 | 62.64 | 173.18 |

FP8 KV (`-- --kv-cache-dtype fp8`) increased reported capacity from 1,053,181 to 1,662,872 tokens (+58%). At 261,120 input tokens it decoded 41.5% faster overall: time per step fell 23.3% (81.70 to 62.64 ms, or +30.4% more steps/s), while emitted decode tokens per step (`(completion_tokens - first_count) / drafts`) rose 8.4% (3.08 to 3.34; server-counter tokens per step rose 8.2% from 3.09 to 3.35, and draft acceptance `accepted / draft` rose from 29.92% to 33.53%, +12.1% relative) on a different output trajectory. Similarly, at 40,960 B, time per step fell 5.6% (+5.9% more steps/s) while decode rate rose 15.5% because emitted decode tokens per step rose 9.1% (server-counter tokens per step +9.0%; draft acceptance 29.41% to 33.36%, +13.4% relative). FP8 also added 10.58 seconds (+7.1%) to first token at 261,120 tokens (the cause—such as KV quantization overhead or attention kernel selection during prefill—was not isolated). At the observed 261,120-token rates an equal-length answer would need about 1,362 decode tokens to offset that extra prefill time, more than the 1,024 tokens left in this request. The actual FP8 response was also longer. All four token hashes changed, and even on the same BF16 KV format the fresh `k7f` 40,960-token prompts completed at 631 and 520 tokens versus 501 and 536 in the potentially prefix-cached `replay` follow-ups, showing greedy sensitivity at long context. Both formats retrieved all 12 labels.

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

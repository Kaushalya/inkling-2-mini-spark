# Long coding generations on one DGX Spark

12 December 2026 · GB10 · Inkling 2 Mini · NVFP4 · DFlash2 · vLLM `0.1.dev25855+g7cb5dae22.cu130`

**Keep seven proposals. For interactive coding, try a 512-token thinking budget per request.** With a 4,096-token total limit, the model started a visible answer on all six prompts, up from two. Three reached a natural stop, up from one. The budget changes the output and may affect correctness. The server default is unchanged.

## Request settings

Use these top-level fields alongside `model` and `messages` in a vLLM chat completion. Omit `thinking_token_budget` to reproduce the control. If using an OpenAI client that accepts `extra_body`, put the two vLLM-specific fields there.

```json
{
  "temperature": 0,
  "max_tokens": 4096,
  "chat_template_kwargs": {"reasoning_effort": "none"},
  "thinking_token_budget": 512
}
```

The total includes reasoning, delimiters and visible content. On this pinned model, the template setting alone still permits thousands of reasoning tokens. The explicit budget brought the first nonblank answer event to a cumulative count of 518 tokens on the six tasks in the first trial. Counts refer to whole streamed batches.

## What the user sees

![Time to first visible content, visible characters and stop status on six coding prompts](inkling-2-mini-gb10-answers.png)

The Python cache answer started after 6.4 seconds instead of 26.8. PostgreSQL went from 32.3 to 8.4 seconds. The other four controls ran out of tokens before emitting an answer, so a six-task median time to first answer for the control is unavailable. The budgeted median was **7.6 seconds**. TypeScript, the Rust log aggregator and PostgreSQL stopped naturally. The Python cache, Python scheduler and Rust store ran out of tokens.

The first budgeted run took 205.4 seconds in total, down from 274.9 seconds. It generated 21,895 tokens versus 24,440 and spent more of them on code. This 25% reduction in elapsed time combines different response lengths and different content. Visible character count measures how much reached the user, including partial code. It does not measure correctness.

### Python cache with room to finish

Raising the total limit to 8,192 let both versions finish. The 512-token budget saved **22.3 seconds (38.5%)**. Of that saving, 20.3 seconds came before the first visible code. Once the answer started, the remaining time was similar.

| One request each, same server | No budget | 512 thinking tokens |
| --- | ---: | ---: |
| First visible answer | 26.90 s | 6.61 s |
| First visible answer to end | 30.93 s | 28.94 s |
| Total request time | 57.83 s | 35.55 s |
| Generated tokens including reasoning | 6,609 | 4,609 |
| Visible characters | 11,343 | 11,055 |
| Overall decode tok/s | 114.45 | 129.99 |
| Python test definitions | 19 | 25 |

Both responses stopped naturally and passed Python syntax parsing. Test counts come from function names in the parsed source. The generated programs and their tests were never executed. This pair provides a timing example, with no guarantee of equivalent behavior or a consistent speedup on other tasks.

## Where the speed changes

![Tokens per verification step and decode speed across the first 4,096 output positions](inkling-2-mini-gb10-generation.png)

In the control, every original coding prompt reproduced the token IDs of its 512-token benchmark. **All four were still reasoning at token 512.** The initial speed therefore cannot be attributed to imports or boilerplate.

| Control, six prompts pooled | Emitted tokens per step | Client ms per step | Decode tok/s |
| --- | ---: | ---: | ---: |
| First ~128 tokens | 4.18 | 43.84 | 95.47 |
| ~129–512 | 2.84 | 43.49 | 65.27 |
| After ~512 | 4.20 | 45.36 | 92.53 |

The dip tracks draft acceptance. Step time changed little while the model emitted fewer tokens per verification. Speed recovered even as the context grew. With the thinking budget, the portion after token 512 averaged 5.47 tokens per step and 116.88 tok/s at 46.80 ms per step. That is about 68% of the eight-token maximum per step at seven proposals. This is an acceptance limit at the observed cost. Hardware bandwidth headroom was not measured.

Only two control prompts contributed answer-only windows. Those windows averaged 6.48 tokens per step versus 3.83 for reasoning-only windows. Prompt mix and output content both changed, so these figures cannot establish that code is always easier to predict.

## Draft length and quality

The first four tasks come from the original coding benchmark. Two additional tasks ask for a Python scheduler and a Rust database. Each row represents one warmed server with one greedy request per task. The sequence was control, seven proposals with the budget, five with the budget, then a fresh seven-proposal repeat. Profiling ran on a separate server.

| Run | Visible | Natural stops | Repetition flags | Median tok/s | Pooled tokens per step | Pooled ms per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7, no budget | 2/6 | 1/6 | 0 | 91.04 | 4.02 | 45.06 |
| 7, budget 512 | 6/6 | 3/6 | 0 | 107.20 | 4.95 | 46.21 |
| 5, budget 512 | 6/6 | 3/6 | 1 | 98.82 | 4.14 | 41.63 |
| 7, budget 512, repeat | 6/6 | 3/6 | 0 | 107.59 | 4.94 | 45.81 |

Rates here are diagnostic and include reasoning, missing answers, truncations and flagged responses. Five proposals made each verification faster but lost more tokens per step. All six output hashes changed compared with seven. The Rust store response triggered the repeated eight-word sequence check. That heuristic can flag legitimate repeated code.

The last two proposals became much more valuable once the answer started. In the first budgeted seven-proposal run, positions six and seven were accepted on 6.9% and 4.5% of steps around tokens 129–512. After token 512 those rates rose to 48.8% and 42.5%, contributing about **0.91 accepted tokens per step** together. These are server counters, which can include a few tokens beyond the final stop. The tables count only tokens delivered.

All six budgeted seven-proposal token sequences matched across launches. The repeat took 203.7 seconds, with median time to first visible answer of 7.5 seconds. There was only one unbudgeted six-task run. The two additional prompts broaden the test but do not establish performance on arbitrary projects.

On the final server, the [streaming SQL checks](../scripts/check_quality.py) passed 4/4 with the budget and 3/4 without it. The unbudgeted response to the latest-event task failed the checker. Each task requires a natural stop and the expected rows on two SQLite fixtures, with a 1,024-token total limit. Both other budgeted servers also passed 4/4. Even these short answers changed with the budget enabled, although each stopped before 512 tokens. The archive includes a separate nonstreaming 128-token pilot, excluded from these counts. These checks do not validate the six longer programs.

## Matched comparison with the previous code

Both builds used the same launcher, pinned image, models, server flags and corrected timing harness. Only the mounted mods changed. The previous source was commit `3260005`. Each entry is mean ± 95% Student-t interval over six warm rounds. The November chart and the [December short screen](VALIDATION.md#draft-length) used different workloads or timing rules.

| Workload | Previous mods, tok/s | Current mods, tok/s | Change |
| --- | ---: | ---: | ---: |
| Four sequential greedy tasks × 512 | 71.14 ± 0.26 | 70.97 ± 0.27 | −0.24% |
| Four concurrent × 256 | 122.79 ± 5.16 | 121.90 ± 1.94 | −0.73% |
| Eight concurrent × 256 | 187.40 ± 5.32 | 186.05 ± 5.36 | −0.72% |

The data show no clear engine gain. All 24 greedy coding pairs matched token for token. The sampled concurrent pairs matched in 11/24 and 6/48 cases, respectively. Concurrent rates include prefill and the slowest response. They measure aggregate throughput only.

## GPU profile

A separate seven-proposal server recorded 12 verification steps after a 180-iteration delay during a fixed 1,024-token Python cache request. The trace contains 16,961 GPU kernels and 12 calls to each output head. Kernels covered 43.57 ms of the 44.06 ms average step span (98.9%). This is elapsed time with at least one active kernel. It says nothing about the fraction of peak compute or DRAM bandwidth achieved.

| Kernel group | ms per step |
| --- | ---: |
| All expert matrix multiplications | 28.80 |
| W4A4 expert input and gate projections (w13) | 17.47 |
| W4A4 expert output projection (w2) | 8.58 |
| W4A16 coda projections | 2.75 |
| Target output head | 1.28 |
| Draft output head | 1.27 |
| Expert row alignment | 0.14 |

Times use the union of intervals within each group. The first row includes the next three rows. Different groups can overlap. In particular, the SiTU quantization kernel covered 17.43 ms, but only 0.17 ms fell outside expert matrix multiplications. Adding those durations would double-count GPU time.

### Variation across expert calls

Expert matrix multiplications covered 65.4% of the measured span. W4A4 `w13` alone covered 39.65%. The table uses the individual kernel durations from the [archived trace](results/2026-12-12-nvfp4-kernels.json.gz), rounded to microseconds. P90 uses the nearest rank.

| Projection | Calls | Min (µs) | Median (µs) | Mean (µs) | P90 (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A4 `w13` | 528 | 176 | 361 | 397 | 487 | 1,465 |
| W4A4 `w2` | 528 | 90 | 182 | 195 | 232 | 1,013 |

Across the 12 steps, 25 of the 528 `w13` calls exceeded 700 µs. The trace lacks per-call expert counts, padding and hardware counters, so it cannot establish why these calls were slower.

### Proposed experiments

1. Record distinct experts, routed rows and padded rows per layer. Compare fast and slow calls with similar routing and measure DRAM traffic and L2 hit rates.
2. Replay those routes with cold weights and CUDA graphs. Compare the [current small-batch tile](../mods/inkling2-perf-opt/inkling2_humming_opt.py) of `(32, 256, 128)` against compatible smaller tiles, starting with `(16, 256, 128)`. Tune `w13` first, then `w2`. Check the combined cost because changing block height can prevent reuse of the expert alignment.
3. Test each candidate between two control runs at the same thinking budget and draft length. Compare full 4,096- and 8,192-token requests, output hashes, SQL results and concurrent throughput.

These experiments have not been run. A 10% reduction in `w13` duration would save at most about 1.75 ms per step, equivalent to about 4.1% more throughput if acceptance and other work stayed fixed and the entire saving reached the critical path.

## Reproduction and measurement details

One server ran at a time with the performance CPU governor, no competing compute jobs, a shared compilation cache and a 97 GiB watchdog on driver residency plus container anonymous memory. No power settings changed. The [measurement archive](results/2026-12-12-long-generation.json.gz) includes image and weight pins, launcher and mod checksums, launch arguments, sampled resource usage, raw stream boundaries and speculative counters, timings and hashes. The host copy and matrix throughput probes are from the [same day's validation](VALIDATION.md). No generated text is stored.

```bash
./serve.sh nvfp4 --host 127.0.0.1 --draft-tokens 7 \
  --cache-dir "$HOME/.cache/inkling-bench" --gpu-memory-utilization 0.60 \
  -- --max-num-seqs 8 --safetensors-load-strategy eager
```

Run each comparison on an idle server. Use a fresh launch for each configuration. The unbudgeted six-task control followed the matched sweep on the same server. The 8,192-token pair used the second budgeted seven-proposal server. Prefix cache counts were unavailable for the long requests. Prompt reuse can affect time to first token.

```bash
python3 scripts/bench_5x.py --workloads coding c4 c8 --runs 6 --tokens 512 \
  --concurrent-tokens 256 --label current --out matched.json
python3 -m scripts.bench_generation --label current --out current.json
python3 -m scripts.bench_generation --label cap7 --thinking-budget 512 --out cap7.json
python3 -m scripts.bench_generation --tasks python_ttl_lru --tokens 8192 \
  --label python-standard --out python-standard.json
python3 -m scripts.bench_generation --tasks python_ttl_lru --tokens 8192 \
  --thinking-budget 512 --label python-cap --out python-cap.json
python3 -m scripts.check_quality --out no-budget-quality.json
python3 -m scripts.check_quality --thinking-budget 512 --out cap7-quality.json
```

For the five-proposal run, restart with `--draft-tokens 5` and change the label and output file. To reproduce the previous build, copy the current launcher into a temporary directory, extract `git archive 3260005 mods` there and run that copy with identical options. Always run the current client from the repository root.

The long-generation harness writes after each task. Missing or flagged answers cause a nonzero exit after saving the data. A truncated answer can pass the text checks. Use `complete` for natural stopping and `valid` for nonempty, unflagged output with a Python syntax check on completed Python responses.

The client measures first visible content from request submission and decode speed from the first timed token to the last. It polls the server's cumulative metrics at the first stream event at or beyond each 128-token boundary. Polling time is included. The first generated token is excluded from decode counts. Windows use actual token counts and elapsed time. For each window, draft steps plus accepted tokens must equal emitted tokens. The last verification may overshoot by at most the proposal count. Unaligned counters yield null step metrics. The charts pool counts and elapsed time across prompts, with less coverage after early stops.

Rebuild both charts with Pillow installed. The [kernel-only trace](results/2026-12-12-nvfp4-kernels.json.gz) retains names, relative timestamps, durations and stream IDs. The summarizer recognizes shapes specific to this pinned profile.

```bash
python3 scripts/plot_benchmarks.py
python3 scripts/summarize_profile.py docs/results/2026-12-12-nvfp4-kernels.json.gz
```

To capture a comparable trace, use the archive's `trace` server command with a writable cache path. Warm with 96 tokens on the first coding task, POST to `/start_profile`, request 1,024 fixed tokens on that task, then POST to `/stop_profile`. Keep the profiling endpoint on loopback. The profiler is disabled for every timed benchmark.

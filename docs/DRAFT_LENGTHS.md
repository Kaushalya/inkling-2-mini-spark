# DFlash2 beyond seven proposals on DGX Spark

13 December 2026 · GB10 · NVFP4 · DFlash2 · one active coding request at a time

**Keep seven proposals for this workload.** The pinned vLLM runtime executed eight, eleven and fifteen proposals with the original weights. None beat either seven-proposal control on median decode speed.

## What the checkpoint specifies

The [pinned configuration](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/config.json) has `dflash_config.block_size = 8`. The [model card](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) counts one anchor and seven draft tokens in that block. Its example uses SGLang's count of eight. This repository passes the number of **proposals** to vLLM, so the corresponding value is seven.

The pinned image uses `1 + speculative_config.num_speculative_tokens` for the convolution block in `vllm/model_executor/models/qwen3_dflash2.py`. It also sizes the draft query and candidate selection from the configured length. A temporary launcher widened the CLI range for these tests. We left the checkpoint, model code, server defaults and repository launcher unchanged. Successful execution above seven establishes runtime compatibility for this test. The checkpoint does not advertise these longer blocks.

## Matched long-generation results

![Median decode speed and verification time by number of proposals](inkling-2-mini-gb10-draft-lengths.png)

| Proposals | Median tok/s | vs first | Emitted/step | ms/step | First answer (s) | After ~512 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 (first) | 115.44 | — | 4.94 | 42.63 | 7.12 | 126.51 |
| 8 | 111.69 | -3.3% | 5.15 | 44.98 | 7.35 | 126.98 |
| 11 | 105.31 | -8.8% | 5.51 | 51.69 | 7.92 | 117.37 |
| 15 | 90.99 | -21.2% | 5.45 | 58.50 | 8.97 | 102.61 |
| 7 (repeat) | 112.34 | -2.7% | 4.94 | 43.84 | 7.18 | 123.15 |

Eight proposals delivered 4.1% more tokens per step than the first control, but each step took 5.5% longer. The six requests ended in 179.7 s versus 190.9 s because they generated fewer tokens (20,457 versus 21,895) and returned fewer visible characters (48,601 versus 53,816). That shorter wall time does not establish a decoding speedup.

After token 512, eight proposals averaged 126.98 tok/s versus 126.51 and 123.15 for seven. The 0.47 tok/s margin over the faster control is smaller than the gap between controls. Output hashes differed on every prompt between seven and eight. The data do not establish a repeatable advantage for eight.

Each row is a fresh server. Six greedy requests per server used the [same coding prompts](../scripts/bench_generation.py), `reasoning_effort=none`, a 512-token thinking budget and a 4,096-token total limit with natural stopping. The first and last rows bracket the experiment. Each candidate ran once. These comparisons describe six different tasks and do not provide confidence intervals. The harness sends a 64-token warmup before each suite. vLLM also logged some on-demand compilation during inference. Startup time is excluded.

Median tok/s includes reasoning, truncations and flagged responses. The last column pools decode tokens and seconds after the fourth 128-token window, which ends at the first stream boundary on or after token 512. The client times decode between the first and last streamed token counts. Tokens per step and milliseconds per step are pooled ratios of totals. The step time includes client and server overhead. Median first-answer latency runs from request submission to the first nonblank answer content. The [previous day's results](LONG_GENERATIONS.md) used the same workload, but the controls here provide a closer timing comparison.

## Did the extra positions work?

| Proposals | Steps | Draft tokens | 7th | 8th | 11th | 15th | Accepted beyond 7 per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 (first) | 4,427 | 30,989 | 34.8% | — | — | — | 0.000 |
| 8 | 3,974 | 31,792 | 33.4% | 28.4% | — | — | 0.284 |
| 11 | 3,926 | 43,186 | 31.3% | 25.4% | 10.6% | — | 0.714 |
| 15 | 3,853 | 57,795 | 28.6% | 23.2% | 8.7% | 0.7% | 0.724 |
| 7 (repeat) | 4,427 | 30,989 | 34.8% | — | — | — | 0.000 |

The 15-proposal run accepted the 15th token on only 0.7% of steps. Positions 12–15 together added 0.091 accepted tokens per step. Acceptance across positions 8–11 also dropped compared with the 11-proposal run, so positions beyond seven contributed nearly the same total in both runs.

The draft-token counter increased by exactly the requested number per draft step on every coding request. Position percentages divide accepted tokens at that position by all draft steps. The final verification can include accepted tokens beyond the stop, so the emitted rate uses client token counts. Extra positions can change the acceptance of earlier positions and the generated sequence.

## Output checks

| Proposals | Natural stops | Repetition flags | Unflagged stops | SQL passes | Matching token sequences vs first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 (first) | 3/6 | 0 | 3/6 | 4/4 | — |
| 8 | 3/6 | 0 | 3/6 | 4/4 | 0/6 |
| 11 | 2/6 | 2 | 1/6 | 3/4 | 0/6 |
| 15 | 2/6 | 1 | 2/6 | 3/4 | 0/6 |
| 7 (repeat) | 3/6 | 0 | 3/6 | 4/4 | 6/6 |

All six prompts produced visible content at each length. The 11- and 15-proposal runs both hit the limit on the Rust log aggregator and failed the latest-event SQL check. Both flagged repeated text on the Python scheduler, and the 11-proposal run also flagged the PostgreSQL migration. These runs returned nonzero benchmark and SQL exit codes. The table retains all results for diagnosis.

A natural stop does not establish correctness. A repetition flag means the same eight-word sequence occurred at least six times, which can also happen in legitimate code. The [SQL smoke test](../scripts/check_quality.py) checks results on two SQLite fixtures per task with a separate 1,024-token maximum and the same thinking budget. We did not execute the generated long programs or test concurrent load, context capacity or other draft lengths here.

## Reproduce

The [archive](results/2026-12-13-draft-lengths.json.gz) includes model and image pins, server commands, sampled resource usage, per-request timing, output hashes, SQL checks, window boundaries and raw speculative counters. No generated text is included. The server used the performance CPU governor, offline model files, shared compilation caches and a 97 GiB watchdog on driver residency plus container anonymous memory. No competing GPU compute jobs ran. On shutdown the Python resource tracker warned about semaphores. All five servers exited and no matching semaphore files remained in shared memory.

From the repository root, make a disposable launcher with the same range change as the experiment. The upper bound of 15 is the largest value tested here.

```bash
work=$(mktemp -d)
cp -r mods "$work/"
python3 - "$work" <<'PY'
from pathlib import Path
import sys

source = Path("serve.sh").read_text()
assert source.count("^[1-7]$") == 1
source = source.replace("^[1-7]$", "^([1-9]|1[0-5])$")
source = source.replace("Expected --draft-tokens 1-7", "Expected --draft-tokens 1-15")
(Path(sys.argv[1]) / "serve.sh").write_text(source)
PY
k=8
bash "$work/serve.sh" nvfp4 --draft-tokens "$k" --host 127.0.0.1 --port 18178 \
  --cache-dir "$work/cache" --gpu-memory-utilization 0.60 \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -- --max-num-seqs 8 --safetensors-load-strategy eager
```

In a second terminal, run both checks after the server is ready. A failed check returns nonzero after saving diagnostics. Inspect the output before proceeding.

```bash
label=k8
url=http://127.0.0.1:18178/v1
python3 -m scripts.bench_generation --label "$label" --base-url "$url" \
  --tokens 4096 --thinking-budget 512 --out "$label-gen.json"
python3 -m scripts.check_quality --base-url "$url" --thinking-budget 512 --out "$label-sql.json"
```

For the full sweep, start a fresh server for each value in order (7, 8, 11, 15, 7), reuse the same cache directory and label the runs `k7a`, `k8`, `k11`, `k15`, `k7b`. Stop each server after its requests finish before launching the next.

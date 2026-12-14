# Accuracy & Distribution-Drift Comparison (Baseline: `lossless`)

December 14, 2026 · NVIDIA GB10 · `thinkingmachines/Inkling-2-Mini` · `temperature=0.0` · `reasoning_effort=none` · `thinking_budget=128` · `max_tokens=2048` (`crux_max_tokens=1024`) · `--max-num-seqs 16` · concurrency `16`

**Summary:** Across 2,683 generative tasks (`HumanEval+`, `MBPP+`, `CRUXEval-O`, `CRUXEval-I`, `IFEval`) and 6,300 teacher-forced KL token positions (64 multi-domain probes):

- **`tuned`** matches or edges out `lossless` across the board (`78.70%` vs. `78.00%` macro, `+0.70 pp`) with near-zero logit drift (`Mean KL = 0.00029`, `99.56%` top-1 agreement, `+0.033%` PPL).
- **`mxfp8`** is statistically indistinguishable from `lossless` (`78.02%` macro, `+0.02 pp`, all McNemar `p >= 0.29`) with small distribution drift (`Mean KL = 0.00928`, `97.16%` top-1 agreement, `+0.057%` PPL) and `+7.0%` aggregate eval throughput.
- **`nvfp4`** delivers the highest throughput (`406.6 tok/s`, `+13.9%`) and stays within noise on `MBPP+`, `CRUXEval-O/I`, and `IFEval` (`77.56%` macro, `-0.45 pp`), while showing a measurable precision step (`Mean KL = 0.01847`, `95.84%` top-1 agreement, `+0.925%` PPL) and a statistically significant `-3.66 pp` drop on `HumanEval+` (6 regressions, 0 improvements: `HumanEval/93, 115, 118, 128, 140, 154`, exact McNemar `p = 0.0313`).
- **Default-reasoning `HumanEval+` follow-up (`reasoning_effort=0.9`, unbudgeted, `max_tokens=16384`):** With full reasoning, `nvfp4`'s `HumanEval+` drop disappears—it recovers to **`89.63%`** (`147/164`, `-0.61 pp`, 5 regressions / 4 improvements, McNemar `p = 1.0000`) and leads base `HumanEval` (`94.51%`) while running **+20.3%** faster than `lossless` (`468.7` vs. `389.5 tok/s`). All four profiles are statistically indistinguishable (`p >= 0.73`).

> **Note on `thinking_budget=128`:** On this pinned Inkling 2 Mini checkpoint, `reasoning_effort="none"` alone still permits long reasoning traces, while `thinking_token_budget=0` triggers a repeating `<|message_model|><|content_thinking|><|end_message|>` control-token loop. Setting `reasoning_effort="none"` with `thinking_token_budget=128` avoids the loop and keeps truncation under 0.9% across all profiles.

## 1. Benchmark Accuracy vs. Baseline

| Benchmark | N | `lossless` (95% CI) | `tuned` | Δ `tuned` | `mxfp8` | Δ `mxfp8` | `nvfp4` | Δ `nvfp4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval (base) | 164 | 92.68% (152/164, [87.6, 95.8]) | 93.29% (153/164) | +0.61 pp | 90.85% (149/164) | -1.83 pp | 89.63% (147/164) | -3.05 pp |
| HumanEval+ (plus) | 164 | 89.02% (146/164, [83.3, 92.9]) | 89.63% (147/164) | +0.61 pp | 86.59% (142/164) | -2.44 pp | 85.37% (140/164) | -3.66 pp |
| MBPP (base) | 378 | 88.89% (336/378, [85.3, 91.7]) | 88.36% (334/378) | -0.53 pp | 89.95% (340/378) | +1.06 pp | 88.36% (334/378) | -0.53 pp |
| MBPP+ (plus) | 378 | 75.93% (287/378, [71.4, 80.0]) | 75.93% (287/378) | 0.00 pp | 76.72% (290/378) | +0.79 pp | 75.93% (287/378) | 0.00 pp |
| CRUXEval-O | 800 | 72.00% (576/800, [68.8, 75.0]) | 73.88% (591/800) | +1.88 pp | 72.12% (577/800) | +0.12 pp | 73.12% (585/800) | +1.12 pp |
| CRUXEval-I | 800 | 70.62% (565/800, [67.4, 73.7]) | 71.62% (573/800) | +1.00 pp | 71.12% (569/800) | +0.50 pp | 70.38% (563/800) | -0.25 pp |
| IFEval Prompt (strict) | 541 | 82.44% (446/541, [79.0, 85.4]) | 82.44% (446/541) | 0.00 pp | 83.55% (452/541) | +1.11 pp | 82.99% (449/541) | +0.55 pp |
| IFEval Prompt (loose) | 541 | 87.06% (471/541, [84.0, 89.6]) | 86.69% (469/541) | -0.37 pp | 85.77% (464/541) | -1.29 pp | 86.51% (468/541) | -0.55 pp |
| IFEval Inst (strict) | 834 | 87.53% (730/834) | 88.01% (734/834) | +0.48 pp | 88.37% (737/834) | +0.84 pp | 88.37% (737/834) | +0.84 pp |
| **Macro Avg (5 primary)** | — | **78.00%** | **78.70%** | **+0.70 pp** | **78.02%** | **+0.02 pp** | **77.56%** | **-0.45 pp** |

## 2. Paired Flips & Exact McNemar Significance

| Benchmark | Profile | Both Pass | Both Fail | Regress (P→F) | Improve (F→P) | Flip % | McNemar p | Exact Match % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval (base) | `tuned` | 149 | 8 | 3 | 4 | 4.27% | 1.0000 | 42.68% |
| HumanEval (base) | `mxfp8` | 147 | 10 | 5 | 2 | 4.27% | 0.4531 | 43.90% |
| HumanEval (base) | `nvfp4` | 147 | 12 | 5 | 0 | 3.05% | 0.0625 | 35.37% |
| HumanEval+ (plus) | `tuned` | 143 | 14 | 3 | 4 | 4.27% | 1.0000 | 42.68% |
| HumanEval+ (plus) | `mxfp8` | 140 | 16 | 6 | 2 | 4.88% | 0.2891 | 43.90% |
| HumanEval+ (plus) | `nvfp4` | 140 | 18 | 6 | 0 | 3.66% | 0.0313 | 35.37% |
| MBPP (base) | `tuned` | 329 | 37 | 7 | 5 | 3.17% | 0.7744 | 53.17% |
| MBPP (base) | `mxfp8` | 333 | 35 | 3 | 7 | 2.65% | 0.3437 | 51.59% |
| MBPP (base) | `nvfp4` | 330 | 38 | 6 | 4 | 2.65% | 0.7539 | 47.35% |
| MBPP+ (plus) | `tuned` | 280 | 84 | 7 | 7 | 3.70% | 1.0000 | 53.17% |
| MBPP+ (plus) | `mxfp8` | 282 | 83 | 5 | 8 | 3.44% | 0.5811 | 51.59% |
| MBPP+ (plus) | `nvfp4` | 280 | 84 | 7 | 7 | 3.70% | 1.0000 | 47.35% |
| CRUXEval-O | `tuned` | 557 | 190 | 19 | 34 | 6.62% | 0.0534 | 79.62% |
| CRUXEval-O | `mxfp8` | 541 | 188 | 35 | 36 | 8.88% | 1.0000 | 76.12% |
| CRUXEval-O | `nvfp4` | 546 | 185 | 30 | 39 | 8.62% | 0.3356 | 76.00% |
| CRUXEval-I | `tuned` | 532 | 194 | 33 | 41 | 9.25% | 0.4160 | 67.38% |
| CRUXEval-I | `mxfp8` | 535 | 201 | 30 | 34 | 8.00% | 0.7080 | 67.25% |
| CRUXEval-I | `nvfp4` | 520 | 192 | 45 | 43 | 11.00% | 0.9152 | 61.38% |
| IFEval Prompt (strict) | `tuned` | 420 | 69 | 26 | 26 | 9.61% | 1.0000 | 4.25% |
| IFEval Prompt (strict) | `mxfp8` | 419 | 62 | 27 | 33 | 11.09% | 0.5190 | 3.14% |
| IFEval Prompt (strict) | `nvfp4` | 419 | 65 | 27 | 30 | 10.54% | 0.7914 | 2.96% |
| IFEval Prompt (loose) | `tuned` | 448 | 49 | 23 | 21 | 8.13% | 0.8804 | 4.25% |
| IFEval Prompt (loose) | `mxfp8` | 442 | 48 | 29 | 22 | 9.43% | 0.4011 | 3.14% |
| IFEval Prompt (loose) | `nvfp4` | 445 | 47 | 26 | 23 | 9.06% | 0.7754 | 2.96% |

## 3. Teacher-Forced Distribution Drift vs. Baseline (KL / JSD / Top-k / PPL)

| Profile | Positions | Mean KL(base‖cand) | p95 KL | Mean JSD | Top-1 Agree | Top-5 Overlap | Base PPL | Cand PPL | ΔPPL % | Mean \|Δlogp\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tuned` | 6300 | 0.00029 | 0.00064 | 0.00006 | 99.56% | 98.93% | 3.1265 | 3.1275 | +0.033% | 0.00808 |
| `mxfp8` | 6300 | 0.00928 | 0.03954 | 0.00217 | 97.16% | 93.30% | 3.1265 | 3.1283 | +0.057% | 0.06882 |
| `nvfp4` | 6300 | 0.01847 | 0.07642 | 0.00418 | 95.84% | 90.54% | 3.1265 | 3.1554 | +0.925% | 0.10336 |

## 4. Output Length, Truncation & Eval Throughput

| Profile | Tasks | Mean Output Tok | Total Output Tok | Truncated | Total Wall (s) | Agg Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless` | 2683 | 241.5 | 648021 | 23 (0.86%) | 1815.5 | 356.9 |
| `tuned` | 2683 | 241.0 | 646631 | 20 (0.75%) | 1760.6 | 367.3 |
| `mxfp8` | 2683 | 238.9 | 640866 | 14 (0.52%) | 1678.5 | 381.8 |
| `nvfp4` | 2683 | 236.3 | 633921 | 15 (0.56%) | 1558.9 | 406.6 |

## 5. HumanEval+ Follow-up: Default Reasoning Effort (`0.9`, Unbudgeted)

To test whether `nvfp4`'s `-3.66 pp` `HumanEval+` drop under `thinking_budget=128` persists with full reasoning, we re-ran all 164 `HumanEval+` tasks with `reasoning_effort=default` (`0.9`), no `thinking_token_budget`, `max_tokens=16384`, `temperature=0.0`, and concurrency `16` (51m 13s total across all four profiles).

| Profile | HumanEval (base) | Δ base | HumanEval+ (plus) | Δ plus | Flips (P→F / F→P) | McNemar p (plus) | Mean Tok | Truncated (16K) | Wall (s) | Agg tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless` | 93.29% (153/164) | — | 90.24% (148/164) | — | — | — | 1,990.1 | 10 (6.10%) | 837.9 | 389.5 |
| `tuned` | 93.90% (154/164) | +0.61 pp | **90.24%** (148/164) | 0.00 pp | 4 / 4 | 1.0000 | 1,909.2 | 10 (6.10%) | 732.2 | 427.6 (+9.8%) |
| `mxfp8` | 93.90% (154/164) | +0.61 pp | 89.02% (146/164) | -1.22 pp | 5 / 3 | 0.7266 | 1,853.9 | 10 (6.10%) | 665.5 | 456.8 (+17.3%) |
| `nvfp4` | **94.51%** (155/164) | +1.22 pp | 89.63% (147/164) | -0.61 pp | 5 / 4 | 1.0000 | 1,853.1 | 9 (5.49%) | 648.3 | **468.7 (+20.3%)** |

Key observations:
- **Full reasoning closes the `nvfp4` gap:** `nvfp4` rose from `85.37%` (`thinking_budget=128`) to `89.63%` (`-0.61 pp` vs. `lossless`, `p = 1.0000`) and topped base `HumanEval` at `94.51%`. None of `tuned`, `mxfp8`, or `nvfp4` differs significantly from `lossless` (`p >= 0.73`).
- **Over-thinking dominates remaining failures:** `9–10` of the `16–18` `HumanEval+` failures per profile hit the 16,384-token limit (`HumanEval/76, 116, 134, 145` truncated across all four profiles), leaving only `6–8` non-truncated logic failures out of 164 tasks.
- **Larger throughput gain on longer traces:** At ~1.9K tokens/problem, `nvfp4` achieved `+20.3%` higher aggregate eval throughput than `lossless` (`468.7` vs. `389.5 tok/s`).

## How to Reproduce

```bash
uv sync
./scripts/run_eval_sweep.sh --out-root eval_results/budget128 lossless tuned mxfp8 nvfp4
```

To reproduce the default-reasoning `HumanEval+` follow-up:

```bash
./scripts/run_eval_sweep.sh --out-root eval_results/humaneval_default_reasoning \
    --tasks humaneval --reasoning-effort default --thinking-budget none --max-tokens 16384 \
    lossless tuned mxfp8 nvfp4
```

Raw comparison summary archives: [`2026-12-14-accuracy-budget128.json.gz`](results/2026-12-14-accuracy-budget128.json.gz) and [`2026-12-14-humaneval-default-reasoning.json.gz`](results/2026-12-14-humaneval-default-reasoning.json.gz).

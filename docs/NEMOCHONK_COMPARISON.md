# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) vs. Inkling 2 Mini on DGX Spark

December 18, 2026 · Single NVIDIA DGX Spark (GB10, SM 12.1, aarch64, 119 GiB unified memory, Driver `580.196.07`, CUDA `13.0`)

**Summary:** We deployed [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano: 95.2B total / 6.7B active parameters, native MXFP4, 58.98 GiB checkpoint, 1M max context) on a single NVIDIA DGX Spark and ran the same coding accuracy evaluations used in [`ACCURACY.md`](ACCURACY.md) for `thinkingmachines/Inkling-2-Mini` (`temperature=0.0`, `seed=42`, `concurrency=16`).

- **Coding accuracy (2,142 tasks, low/budgeted reasoning):** `NemoChonk-Nano` (`reasoning_effort=low`) achieves a **91.61%** 4-task coding macro average across `HumanEval+`, `MBPP+`, `CRUXEval-O`, and `CRUXEval-I` — **+13.84 to +15.41 pp** ahead of every `Inkling-2-Mini` profile (`76.20%–77.77%`), with statistically significant gains on every single benchmark (`p <= 0.021`) and **+21.9 to +26.8 pp** leads on `CRUXEval-O/I`.
- **Default-reasoning `HumanEval+` (164 tasks, `max_tokens=16384`):** `NemoChonk-Nano` (`reasoning_effort=high`) reaches **98.17%** base / **93.29%** plus (`153/164`) using **half as many tokens** (`964.1` vs. `1,853–1,990` mean tokens) and **5× fewer truncations** (`2` vs. `9–10`) than `Inkling-2-Mini` (`89.02%–90.24%` plus). Even at `reasoning_effort=low` (`2,048`-token cap), `NemoChonk-Nano` reaches **93.90%** plus (`154/164`) in **340.3 s** — beating full-reasoning `Inkling-2-Mini` in **1.9× less wall time** and **5.2× fewer tokens**.
- **Raw throughput & memory trade-off on GB10:** At matched output lengths (~190 tokens/task across 2,142 tasks), `Inkling-2-Mini (nvfp4)` runs **2.66× faster** in aggregate decode throughput (`486.5` vs. `182.8 tok/s`) and uses **~3.4× less weight memory** (`17.58 GiB` vs. `~60 GiB`).
- **MXFP8 vs. BF16 MoE activations on GB10:** Enabling Humming MXFP8 MoE activations (`--quantization-config '{"moe":{"activation":"mxfp8"}}'`) works with zero rebuild (`HummingIndexedExperts [w=float4e2m1, a=float8e4m3]`), but gives only **+4.0%** batched `HumanEval+` throughput (`177.6` vs. `170.8 tok/s`, flat single-stream) because GB10 decode is weight-bandwidth bound, while costing `-2.44 pp` on `HumanEval+` (`91.46%` vs. `93.90%`, `p = 0.125`) and `-11%` KV cache capacity. Default BF16 activations remain preferable on GB10.

---

## 1. Environment & Serving Setup

Because Mistral's preview vLLM fork (`mistral/Mistral5-NemoChonk-Preview`) targets Hopper (SM90) and datacenter Blackwell (SM100/SM103) out of the box, we built the community GB10 Docker image from [`benjaminpetit/nemochonk-gb10`](https://github.com/benjaminpetit/nemochonk-gb10) (commit `ead53fb`), which overlays Mistral's fork onto `vllm/vllm-openai:nightly-5443de9e...` (arm64) and patches 3 architecture checks so SM12x routes to Humming MXFP4 indexed MoE (BF16 activations) and Triton sparse-MQA kernels.

| Property | Value |
| --- | --- |
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`) |
| Checkpoint size on disk | `58.98 GiB` (4 safetensors shards, native MXFP4, ungated) |
| Engine / Image | `nemochonk-vllm` (`vllm 0.35.0rc1.dev1031+g5443de9e9`, `MistralLarge5ForConditionalGeneration` + `MistralLarge5MTP`) |
| Quantization / KV cache | `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`, `kv_cache_dtype=fp8_ds_mla` |
| Speculative decoding | Native MTP (`{"method": "mtp", "num_speculative_tokens": 3}`) |
| Context & GPU memory cap | `--max-model-len 1048576`, `--gpu-memory-utilization 0.80` |
| Cold startup to `/health` | `270 s` (4m 30s, including CUDA graph capture) |
| KV cache capacity | `4,745,320` tokens (`4.53×` concurrency at 1M context) |
| Host unified memory usage | `107 GiB` used / `12 GiB` available (out of `119 GiB` total) |

### Single-Stream Smoke Test

Streaming completions using Mistral's recommended sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`), confirming separate `reasoning` and `content` parsing:

| Prompt | `reasoning_effort` | Tokens (in / out) | TTFT | Decode Time | Decode Speed | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Primes below 100 | `low` | 34 / 184 | 6.94 s\* | 5.34 s | **34.45 tok/s** | Exact list + count (`25`), `finish_reason=stop` |
| Merge intervals (Python) | `high` | 32 / 768 | **0.49 s** | 27.87 s | **27.56 tok/s** | Clean `merge_intervals` implementation (`max_tokens=768`) |

*\*First request included one-time Triton JIT compilation of `_sparse_mqa_bf16_split_kernel`.*  
**Observed MTP=3 acceptance (vLLM logs):** Mean acceptance length **2.55–2.96** (`51.6%–65.4%` average draft acceptance across 3 draft positions).

---

## 2. Coding Accuracy Comparison (2,142 Tasks)

All runs used `scripts/eval_accuracy.py` with `temperature=0.0`, `seed=42`, `concurrency=16`, `max_tokens=2048` (`HumanEval+`, `MBPP+`), and `crux_max_tokens=1024` (`CRUXEval-O`, `CRUXEval-I`).

- `Inkling-2-Mini` profiles used `reasoning_effort=none` with `thinking_token_budget=128` (see [`ACCURACY.md`](ACCURACY.md)).
- `NemoChonk-Nano` does not support `reasoning_effort=none` or `chat_template_kwargs` under `--tokenizer-mode mistral` (valid values are top-level `reasoning_effort` in `['low', 'high', 'max']`), so we ran its lowest setting (`reasoning_effort=low`). Both models produced nearly identical mean token counts across the 2,142 tasks (`189.5` vs. `190.0–191.9` tokens/task).

### Accuracy & Wilson 95% Confidence Intervals

| Benchmark | N | Inkling `lossless` (95% CI) | Inkling `tuned` | Inkling `mxfp8` | Inkling `nvfp4` | **NemoChonk `low` (95% CI)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval (base) | 164 | 92.68% (152/164, [87.6, 95.8]) | 93.29% (153/164) | 90.85% (149/164) | 89.63% (147/164) | **98.17%** (161/164, [94.8, 99.4]) |
| **HumanEval+ (plus)** | 164 | 89.02% (146/164, [83.3, 92.9]) | 89.63% (147/164) | 86.59% (142/164) | 85.37% (140/164) | **93.90%** (154/164, [89.1, 96.7]) |
| MBPP (base) | 378 | 88.89% (336/378, [85.3, 91.7]) | 88.36% (334/378) | 89.95% (340/378) | 88.36% (334/378) | **94.18%** (356/378, [91.3, 96.1]) |
| **MBPP+ (plus)** | 378 | 75.93% (287/378, [71.4, 80.0]) | 75.93% (287/378) | 76.72% (290/378) | 75.93% (287/378) | **80.42%** (304/378, [76.1, 84.1]) |
| **CRUXEval-O** | 800 | 72.00% (576/800, [68.8, 75.0]) | 73.88% (591/800) | 72.12% (577/800) | 73.12% (585/800) | **95.00%** (760/800, [93.3, 96.3]) |
| **CRUXEval-I** | 800 | 70.62% (565/800, [67.4, 73.7]) | 71.62% (573/800) | 71.12% (569/800) | 70.38% (563/800) | **97.12%** (777/800, [95.7, 98.1]) |
| **4-Task Coding Macro** | 2,142 | **76.89%** | **77.77%** | **76.64%** | **76.20%** | **91.61%** |

### Paired Flips & Exact McNemar Significance (`NemoChonk low` vs. Inkling 2 Mini)

| Benchmark | Baseline | Δ | Both Pass | Both Fail | Regress (P→F) | Improve (F→P) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval (base) | Inkling `lossless` | +5.49 pp | 152 | 3 | 0 | 9 | `0.0039` |
| HumanEval+ (plus) | Inkling `lossless` | +4.88 pp | 145 | 9 | 1 | 9 | `0.0215` |
| MBPP (base) | Inkling `lossless` | +5.29 pp | 329 | 15 | 7 | 27 | `0.0008` |
| MBPP+ (plus) | Inkling `lossless` | +4.50 pp | 271 | 58 | 16 | 33 | `0.0213` |
| CRUXEval-O | Inkling `lossless` | **+23.00 pp** | 567 | 31 | 9 | 193 | `4.2e-46` |
| CRUXEval-I | Inkling `lossless` | **+26.50 pp** | 560 | 18 | 5 | 217 | `1.3e-57` |
| HumanEval (base) | Inkling `nvfp4` | +8.54 pp | 147 | 3 | 0 | 14 | `0.0001` |
| HumanEval+ (plus) | Inkling `nvfp4` | +8.54 pp | 139 | 9 | 1 | 15 | `0.0005` |
| MBPP (base) | Inkling `nvfp4` | +5.82 pp | 326 | 14 | 8 | 30 | `0.0005` |
| MBPP+ (plus) | Inkling `nvfp4` | +4.50 pp | 272 | 59 | 15 | 32 | `0.0186` |
| CRUXEval-O | Inkling `nvfp4` | **+21.88 pp** | 575 | 30 | 10 | 185 | `7.3e-43` |
| CRUXEval-I | Inkling `nvfp4` | **+26.75 pp** | 556 | 16 | 7 | 221 | `2.8e-56` |

---

## 3. Coding Throughput, Wall Time & Token Stats (2,142 Tasks, `concurrency=16`)

Totals below cover the 4 coding benchmarks only (excluding `IFEval` and `KL` probes from [`ACCURACY.md`](ACCURACY.md)).

| Model / Profile | Mean Tok | Total Tok | Truncated | Coding Wall Time | Agg Throughput | Relative Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling `lossless` | 191.5 | 410,150 | 11 (0.51%) | 991.7 s (16m 32s) | 413.6 tok/s | 0.85× |
| Inkling `tuned` | 191.5 | 410,289 | 9 (0.42%) | 933.2 s (15m 33s) | 439.7 tok/s | 0.90× |
| Inkling `mxfp8` | 191.9 | 411,039 | 5 (0.23%) | 901.4 s (15m 01s) | 456.0 tok/s | 0.94× |
| Inkling `nvfp4` | 190.0 | 407,044 | 10 (0.47%) | **836.7 s (13m 57s)** | **486.5 tok/s** | **1.00×** |
| **NemoChonk `low`** | **189.5** | **405,933** | 32 (1.49%) | 2,220.6 s (37m 01s) | **182.8 tok/s** | **0.38× (2.66× slower)** |

### Per-Benchmark Breakdown (`NemoChonk low` vs. Inkling `lossless` & `nvfp4`)

| Benchmark | Inkling `lossless` | Inkling `nvfp4` | `NemoChonk low` |
| --- | --- | --- | --- |
| `humaneval` (164) | 273.4 tok · 0 trunc · 155.8 s (`287.8 tok/s`) | 254.8 tok · 0 trunc · 90.4 s (`462.5 tok/s`) | 354.4 tok · 2 trunc · 340.3 s (`170.8 tok/s`) |
| `mbpp` (378) | 201.5 tok · 2 trunc · 197.6 s (`385.4 tok/s`) | 190.2 tok · 0 trunc · 162.0 s (`443.8 tok/s`) | 270.4 tok · 12 trunc · 531.3 s (`192.4 tok/s`) |
| `cruxeval_o` (800) | 177.1 tok · 5 trunc · 312.6 s (`453.3 tok/s`) | 180.5 tok · 7 trunc · 285.7 s (`505.5 tok/s`) | 134.5 tok · 6 trunc · 605.3 s (`177.7 tok/s`) |
| `cruxeval_i` (800) | 184.3 tok · 4 trunc · 325.7 s (`452.7 tok/s`) | 186.2 tok · 3 trunc · 298.6 s (`498.7 tok/s`) | 172.5 tok · 12 trunc · 743.7 s (`185.6 tok/s`) |

---

## 4. Default-Reasoning `HumanEval+` Follow-up (164 Tasks, `max_tokens=16384`)

Matches [`ACCURACY.md` Section 5](ACCURACY.md#5-humaneval-follow-up-default-reasoning-effort-09-unbudgeted) (`temperature=0.0`, `concurrency=16`, unbudgeted default reasoning):

| Model / Profile | HumanEval (base) | HumanEval+ (plus) | Mean / Median Tok | Truncated (16K) | Wall Time | Agg tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling `lossless` (default `0.9`) | 93.29% (153/164) | 90.24% (148/164) | 1,990.1 / 667.5 | 10 (6.10%) | 837.9 s | 389.5 |
| Inkling `tuned` (default `0.9`) | 93.90% (154/164) | 90.24% (148/164) | 1,909.2 / 652.0 | 10 (6.10%) | 732.2 s | 427.6 |
| Inkling `mxfp8` (default `0.9`) | 93.90% (154/164) | 89.02% (146/164) | 1,853.9 / 655.0 | 10 (6.10%) | 665.5 s | 456.8 |
| Inkling `nvfp4` (default `0.9`) | 94.51% (155/164) | 89.63% (147/164) | 1,853.1 / 646.5 | 9 (5.49%) | 648.3 s | **468.7** |
| **NemoChonk `low` (2K cap)** | **98.17% (161/164)** | **93.90% (154/164)** | **354.4 / 281.0** | **2 (1.22%)** | **340.3 s** | 170.8 |
| **NemoChonk `high` (default)** | **98.17% (161/164)** | **93.29% (153/164)** | **964.1 / 439.5** | **2 (1.22%)** | ~1,200 s\* | ~153 (peak) / ~132\* |

*\*On `NemoChonk high`, the first `150/164` tasks completed in `567.6 s` (`152.9 tok/s` agg). The final 2 truncated tasks (`HumanEval/116`, `HumanEval/145`, `16,384` tokens each) took `620.6 s` at concurrency 2 (`52.8 tok/s` combined), exceeding `eval_accuracy.py`'s default `600 s` HTTP timeout on the initial pass before finishing on resume with `--timeout 1200`.*

- **Paired McNemar (`NemoChonk high` vs. Inkling default reasoning):**
  - vs. `Inkling lossless`: base **+4.88 pp** (`0` regress / `8` improve, `p = 0.0078`); plus **+3.05 pp** (`3` regress / `8` improve, `p = 0.2266`).
  - vs. `Inkling nvfp4`: base **+3.66 pp** (`0` regress / `6` improve, `p = 0.0313`); plus **+3.66 pp** (`3` regress / `9` improve, `p = 0.1460`).
  - vs. `NemoChonk low`: base `0.00 pp` (`p = 1.0`); plus `-0.61 pp` (`2` regress / `1` improve, `p = 1.0`).
- **Truncated / failed `HumanEval+` tasks on NemoChonk:**
  - `NemoChonk low` truncations (`2`): `HumanEval/32, 145`; total `plus` failures (`10`): `HumanEval/32, 86, 91, 99, 116, 130, 132, 141, 145, 151`.
  - `NemoChonk high` truncations (`2`): `HumanEval/116, 145`; total `plus` failures (`11`): `HumanEval/22, 32, 86, 91, 99, 116, 132, 141, 145, 151, 163`.

---

## 5. MXFP8 vs. BF16 MoE Activations on GB10

By default, `nemochonk-gb10` runs Humming MXFP4 routed experts with BF16 activations (`HummingIndexedExperts [w=float4e2m1, a=none]`). Because `nemochonk-vllm` (`humming 0.1.20`) already supports `(kMxfp4Static, kMxfp8Dynamic)` on SM121, MXFP8 MoE activations can be enabled directly at launch via `--quantization-config '{"moe":{"activation":"mxfp8"}}'` (zero image rebuild), which loads all 28 target MoE layers plus the MTP MoE layer as `HummingIndexedExperts [w=float4e2m1, a=float8e4m3]`.

### End-to-End Comparison (`reasoning_effort=low`, `concurrency=16`)

| Metric | BF16 Activations (`a=none`) | MXFP8 Activations (`a=float8e4m3`) | Delta |
| --- | ---: | ---: | ---: |
| Startup to `/health` | 270 s | 315 s | +45 s |
| KV cache capacity (`0.80` util) | 4.75M tokens | 4.22M tokens | -11.0% |
| Single-stream (`Primes` / `Coding`) | 34.45 / 27.56 tok/s | 33.49 / 27.80 tok/s | -2.8% / +0.9% |
| `HumanEval+` agg throughput (`c=16`) | 170.8 tok/s (`174.2` gen-only) | **177.6 tok/s** (`181.4` gen-only) | **+4.0%** |
| `HumanEval+` wall time (`164` tasks) | 340.3 s (`354.4` mean tok) | 342.8 s (`371.3` mean tok) | +0.7% |
| `HumanEval` (base) | **98.17%** (161/164) | 96.95% (159/164) | -1.22 pp (`p = 0.50`, 2↓ / 0↑) |
| `HumanEval+` (plus) | **93.90%** (154/164) | 91.46% (150/164) | -2.44 pp (`p = 0.125`, 4↓ / 0↑) |
| Truncated (2K cap) | 2 | 4 | +2 |

- **Paired flips vs. BF16 activations:** `35.4%` exact answer match; regressions on `HumanEval/36, 76` (base) and `HumanEval/22, 36, 76, 163` (plus), with `0` improvements.

### Humming Kernel Microbenchmark (`E=512`, `top_k=10`)

Standalone GB10 kernel timings on NemoChonk's exact routed-expert shapes (`w13: 4096×768`, `w2: 768×4096`) show why MXFP8 activations barely improve decode speed on GB10:

| GEMM | Mode | `M=4` (1 req + MTP=3) | `M=16` (4 reqs + MTP=3) | `M=64` (16 reqs + MTP=3) |
| --- | --- | ---: | ---: | ---: |
| `w13` (`4096×768`) | BF16 (`a=none`) | 277 µs | **986 µs** | 2,753 µs |
| `w13` (`4096×768`) | MXFP8 (`kMxfp8Dynamic`) | **257 µs** | 1,050 µs | **2,752 µs** |
| `w2` (`768×4096`) | BF16 (`a=none`) | **276 µs** | **1,101 µs** | 2,874 µs |
| `w2` (`768×4096`) | MXFP8 (`kMxfp8Dynamic`) | 329 µs | 1,136 µs | **2,735 µs** |

On GB10's unified LPDDR5X (~250–273 GB/s), MoE decode is **weight-bandwidth bound** reading ~60 MB (`M=4`, ~40 active experts) to ~550 MB (`M=64`, ~365 active experts) of MXFP4 weights per GEMM. Quantizing activations to MXFP8 shrinks a comparatively small tensor and speeds up Tensor Core compute rather than DRAM reads (while paying online activation quantization overhead), so default **BF16 activations** remain the better choice on GB10.

---

## 6. Key Takeaways for DGX Spark (GB10)

1. **Substantially higher coding intelligence:** `NemoChonk-Nano` (`95.2B` total / `6.7B` active) outperforms `Inkling-2-Mini` across every coding benchmark, jumping from `~77%` to **`91.61%`** coding macro average, driven especially by code execution/tracing (`CRUXEval-O`: `95.00%`, `CRUXEval-I`: `97.12%`) and near-saturated base `HumanEval` (`98.17%`).
2. **More disciplined reasoning length:** On `HumanEval+`, `NemoChonk low` achieves the highest overall `HumanEval+` score (`93.90%`) in **340.3 s** — **1.9× faster wall-clock time** than `Inkling nvfp4` default reasoning (`648.3 s` for `89.63%`) because it uses `5.2×` fewer tokens (`354` vs. `1,853`). Even at `high`, NemoChonk uses half as many tokens and truncates `5×` less often.
3. **Speed & memory bottleneck on GB10:** At equal token budgets, `Inkling-2-Mini (nvfp4)` is **2.66× faster** (`486.5` vs. `182.8 tok/s` at concurrency 16; `~74 tok/s` vs. `~28–34 tok/s` single-stream) and leaves far more unified memory headroom (`~17.6 GiB` weights vs. `~60 GiB` weights / `107 GiB` total RSS). On GB10, NemoChonk's decode speed is primarily bounded by unified-memory bandwidth reading 512-expert MXFP4 weights (`6.7B` active params) and `MTP=3` speculation (`2.55–2.96` mean accepted tokens/step vs. `DFlash2 k=7`); switching MoE activations from BF16 to MXFP8 adds only `+4.0%` batched tok/s at the cost of lower `HumanEval+` accuracy and smaller KV cache.

---

## 7. Reproducing the Serving Setup

```bash
# 1. Build the GB10-patched vLLM image (~43 GB, no CUDA compilation)
git clone https://github.com/benjaminpetit/nemochonk-gb10.git
docker build -t nemochonk-vllm nemochonk-gb10

# 2. Download weights (~59 GiB, ungated) into ~/.cache/huggingface
uvx --with hf_xet --from huggingface_hub hf download mistralai/NemoChonk-Nano-95B-A7B-Preview

# 3. Launch vLLM on port 8000 (1M context, MTP=3, 80% unified memory cap)
SNAPSHOT=$(ls -d "$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"* | head -n1)
docker run -d --name nemochonk --gpus all --ipc=host \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -p 8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  nemochonk-vllm \
  "/root/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/$(basename "$SNAPSHOT")" \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 1048576 --gpu-memory-utilization 0.80
```

> **Note for `scripts/eval_accuracy.py`:** Mistral's `--tokenizer-mode mistral` requires top-level `"reasoning_effort"` (`low` / `high` / `max`) rather than `chat_template_kwargs.reasoning_effort`. For `max_tokens=16384` runs on GB10, pass `--timeout 1200` so 16K-token stragglers do not hit the default `600 s` HTTP timeout.

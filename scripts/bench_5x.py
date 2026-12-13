#!/usr/bin/env python3
"""Statistical benchmark suite for Inkling 2 Mini on a single DGX Spark.

Runs repeated measurements for each workload (default N=5) and computes sample
mean, sample variance, sample std, and 95% Student-t confidence intervals.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

# Student's t critical values (two-sided 95% CI, alpha=0.05) by df = n - 1
T_CRIT_95 = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}

CODE_SYSTEM = (
    "You are an expert software engineer. Output only the requested source code "
    "without Markdown fences or explanatory prose. Produce complete, executable code."
)
CODE_TASKS = [
    (
        "python_ttl_lru",
        (
            "Write a Python 3 module implementing a thread-safe, bounded LRU "
            "cache with per-entry TTL. Use only the standard library. Include type hints, "
            "get, set, delete, clear, capacity eviction, lazy expiry, cache statistics, and "
            "comprehensive unittest tests with a controllable clock. Return only the full "
            "module source code."
        ),
    ),
    (
        "typescript_async_map",
        (
            "Write a strict TypeScript implementation of an asynchronous "
            "map function with a configurable concurrency limit. It must preserve input "
            "order, stop scheduling after the first failure, support AbortSignal, clean up "
            "listeners, and handle synchronous callback exceptions. Include dependency-free "
            "tests and return only the complete source code."
        ),
    ),
    (
        "rust_log_aggregator",
        (
            "Write a Rust program using only the standard library that parses "
            "streaming web-server log lines, rejects malformed records without panicking, "
            "and aggregates request counts, byte totals, status classes, and the ten busiest "
            "paths. Define clear data types, avoid unnecessary allocation, include unit "
            "tests, and return only the complete source code."
        ),
    ),
    (
        "postgres_event_analytics",
        (
            "Write a PostgreSQL migration for users and immutable product "
            "events, including constraints, partitioning by month, appropriate indexes, and "
            "safe creation of the next partition. Then provide SQL queries for daily active "
            "users, a seven-day rolling average, and weekly signup-cohort retention. Include "
            "SQL comments and return only executable SQL."
        ),
    ),
]

SAMPLED_PROMPTS = [
    (
        "Explain how speculative decoding improves autoregressive language-model inference. "
        "Discuss draft acceptance, verification cost, mean accepted length, time to first token, "
        "and output-token throughput with a worked numerical example."
    ),
    (
        "Write a Python implementation of a lock-free ring buffer and explain memory ordering "
        "guarantees, false sharing, and cache-line padding in detail."
    ),
    (
        "Design a fault-tolerant distributed rate limiter using token buckets and Redis. "
        "Analyze clock skew, atomic Lua scripts, failover modes, and tail latency tradeoffs."
    ),
]

CONC_PROMPTS = [
    (
        "Explain B-tree vs LSM-tree storage engines in databases, covering write amplification, "
        "read amplification, compaction strategies, and bloom filters."
    ),
    (
        "Write a concise guide to Linux epoll internals, edge-triggered vs level-triggered modes, "
        "and thundering herd mitigation."
    ),
    (
        "Explain how CUDA warp scheduling, shared memory bank conflicts, and memory coalescing "
        "affect GEMM kernel throughput."
    ),
    (
        "Design a consistent hashing ring with virtual nodes in Python and analyze key movement "
        "when nodes join or leave."
    ),
]

SPEC_COUNTERS = {
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "draft": "vllm:spec_decode_num_draft_tokens_total",
    "drafts": "vllm:spec_decode_num_drafts_total",
}
PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]Inf)(?:\s+\d+)?$"
)


def summarize(samples: list[float]) -> dict[str, Any]:
    n = len(samples)
    # Omit intervals without a variance estimate or a tabulated t quantile.
    std = statistics.stdev(samples) if n > 1 else None
    return {
        "n": n,
        "mean": statistics.fmean(samples) if n else None,
        "median": statistics.median(samples) if n else None,
        "variance": statistics.variance(samples) if n > 1 else None,
        "std": std,
        "ci95": T_CRIT_95[n - 1] * std / math.sqrt(n) if n - 1 in T_CRIT_95 else None,
        "samples": samples,
    }


def get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urlopen(Request(url), timeout=timeout) as resp:
        return json.load(resp)


def fetch_spec_metrics(base_url: str) -> dict[str, float] | None:
    metrics_url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urlopen(Request(metrics_url), timeout=15.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    return parse_spec_metrics(text)


def parse_spec_metrics(text: str) -> dict[str, float] | None:
    # A dedicated single-engine server is required. Never sum unrelated series.
    names_to_keys = {v: k for k, v in SPEC_COUNTERS.items()}
    names_to_keys["vllm:prompt_tokens_cached_total"] = "cached"
    out = {}
    engines = set()
    for line in text.splitlines():
        m = PROM_LINE.match(line.strip())
        if not m:
            continue
        name, labels, raw = m.groups()
        key = names_to_keys.get(name)
        if name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            position = re.search(r'position="([0-9]+)"', labels or "")
            if position:
                key = "pos_" + position.group(1)
        if key is not None:
            engine = re.search(r'(?:^|,)\s*engine="([^"]*)"', labels or "")
            if engine:
                engines.add(engine[1])
            val = float(raw)
            if len(engines) > 1 or key in out or not math.isfinite(val) or val < 0:
                return None
            out[key] = val
    return out if SPEC_COUNTERS.keys() <= out.keys() else None


def spec_delta(
    before: dict[str, float] | None, after: dict[str, float] | None
) -> dict[str, float] | None:
    if (
        not before
        or not after
        or before.keys() != after.keys()
        or not SPEC_COUNTERS.keys() <= before.keys()
    ):
        return None
    d = {k: after[k] - before[k] for k in before}
    if min(d.values()) < 0 or d["drafts"] <= 0 or d["draft"] < d["drafts"] or d["accepted"] > d["draft"]:
        return None
    positions = [v for k, v in d.items() if k.startswith("pos_")]
    if positions and (
        any(f"pos_{i}" not in d for i in range(len(positions)))
        or sum(positions) != d["accepted"]
        or max(positions) > d["drafts"]
    ):
        return None
    d["acceptance_pct"] = 100.0 * d["accepted"] / d["draft"]
    d["mean_accepted_len"] = 1.0 + d["accepted"] / d["drafts"]
    return d


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int = 42,
    ignore_eos: bool = True,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    timeout: float = 300.0,
    first_event: threading.Event | None = None,
    on_tokens: Callable[[int, float, str, str], None] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "return_token_ids": True,
    }
    if reasoning_effort is not None:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if thinking_budget is not None:
        if not 0 <= thinking_budget < max_tokens:
            raise ValueError("The thinking budget must be nonnegative and leave room for an answer")
        payload["thinking_token_budget"] = thinking_budget
    req = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    pieces, answer, token_ids = [], [], []
    first_count = last_count = 0
    gaps_ms = []
    finish_reason = None
    done = False
    usage: dict[str, Any] | None = None
    with urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ev = json.loads(data)
            if "error" in ev:
                raise RuntimeError(f"Stream error: {ev['error']}")
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                finish_reason = ch.get("finish_reason") or finish_reason
                txt = delta.get("content") or ""
                reason = delta.get("reasoning") or delta.get("reasoning_content") or ""
                pieces.append(reason + txt)
                answer.append(txt)
                token_ids.extend(ch.get("token_ids") or [])
                # Use the count belonging to this event, including invisible tokens.
                count = (ev.get("usage") or {}).get("completion_tokens", len(token_ids))
                if count < last_count:
                    raise ValueError("Stream token counter went backwards")
                if count > last_count:
                    now = time.perf_counter()
                    if last_t is not None:
                        gaps_ms.append(1000 * (now - last_t))
                    last_t = now
                    last_count = count
                    if first_t is None:
                        first_t, first_count = last_t, count
                        if first_event is not None:
                            first_event.set()
                    if on_tokens is not None:
                        on_tokens(count, now - first_t, txt, reason)
    t1 = time.perf_counter()
    if not done or not finish_reason or not usage:
        raise ValueError("Incomplete stream, missing finish reason or usage")
    pt, ct = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    if ct <= 0 or (ignore_eos and (ct != max_tokens or finish_reason != "length")):
        raise ValueError(f"Unexpected completion length {ct}/{max_tokens} ({finish_reason})")
    text = "".join(pieces)
    final_answer = "".join(answer)
    if not text.strip() or first_t is None or last_t is None or last_t <= first_t or last_count != ct:
        raise ValueError("Unmeasurable stream: need text and two increasing timed token counts")
    ttft, span = first_t - t0, last_t - first_t
    if pt <= 0 or ttft <= 0:
        raise ValueError("Unmeasurable prefill")
    # Flag gross repetition without storing raw model output.
    words = text.split()
    repeats = Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
    repeated = max(repeats.values(), default=0) >= 6
    return {
        "prompt_tokens": pt,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": ct,
        "finish_reason": finish_reason,
        "first_count": first_count,
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "decode_s": span,
        "max_stream_gap_ms": max(gaps_ms),
        "p95_stream_gap_ms": sorted(gaps_ms)[math.ceil(0.95 * len(gaps_ms)) - 1],
        "decode_tps": (ct - first_count) / span,
        "prefill_tps": pt / ttft,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "token_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()
        if len(token_ids) == ct
        else None,
        **(
            {"prefix_512_sha256": hashlib.sha256(json.dumps(token_ids[:512]).encode()).hexdigest()}
            if on_tokens is not None and len(token_ids) == ct and ct >= 512
            else {}
        ),
        "prompt_sha256": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
        "repeated": repeated,
        "answer_chars": len(final_answer),
        "reasoning_chars": len(text) - len(final_answer),
        "text": final_answer,
    }


def make_filler_prompt(
    approx_tokens: int, nonce: str, needles: list[tuple[str, str]] | None = None
) -> str:
    base_para = (
        "Distributed systems achieve fault tolerance through state machine replication, "
        "quorum consensus protocols, write-ahead logging, and deterministic recovery. "
        "Careful memory layout and batched scheduling minimize tail latency under mixed load. "
    )
    n_paras = max(4, approx_tokens // 38)
    parts = [f"Session ID: {nonce}.\n"]
    positions = {}
    if needles:
        for idx, (k, v) in enumerate(needles):
            pos = int((idx + 1) * n_paras / (len(needles) + 1))
            positions[pos] = f"\nPUBLIC CATALOG: The exhibit label for {k} is {v}.\n"
    for i in range(n_paras):
        parts.append(f"[Block {i:04d}] {base_para}")
        if i in positions:
            parts.append(positions[i])
    if needles:
        parts.append(
            "\nReturn all three public exhibit labels (ALPHA, BETA, GAMMA) verbatim in a single line, "
            "followed by a concise technical explanation of consensus protocols."
        )
    else:
        parts.append("\nSummarize the key systems theme in one word.")
    return "".join(parts)


def sized_prompt(base_url, model, target, nonce, needles=None):
    """Size the *templated* chat request on the server before timing it."""
    url = base_url.removesuffix("/v1") + "/tokenize"
    approx = target * 4 // 5  # Avoid exceeding the model limit on the first estimate.
    for _ in range(4):
        prompt = make_filler_prompt(approx, nonce, needles)

        def count(text):
            data = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                    "add_generation_prompt": True,
                }
            ).encode()
            with urlopen(
                Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=120
            ) as r:
                return json.load(r)["count"]

        n = count(prompt)
        if 0 <= target - n <= 128:
            for _ in range(3):
                if n == target:
                    return prompt
                if n > target:
                    break
                prompt = prompt.replace("\n", " x" * (target - n) + "\n", 1)
                n = count(prompt)
        approx = round(approx * (target - 64) / n)
    raise ValueError(f"Could not size prompt to {target} tokens")


def summarize_round(outputs, before, after, wall=None):
    spec = spec_delta(before, after)
    result = {"before": before, "after": after, "spec": spec, "requests": outputs}
    if spec:
        result["per_position_pct"] = [
            100 * spec[key] / spec["drafts"]
            for key in sorted((key for key in spec if key.startswith("pos_")), key=lambda k: int(k[4:]))
        ]
    if wall is not None:
        result["wall_s"] = wall
        result["tps"] = sum(o["completion_tokens"] for o in outputs) / wall
    else:
        result["tps"] = statistics.fmean(o["decode_tps"] for o in outputs)
        result["ttft_ms"] = 1000 * statistics.fmean(o["ttft_s"] for o in outputs)
        # Client-side estimate. Only use aligned counters on isolated sequential requests.
        result["step_ms"] = None
        if spec and all(o["first_count"] == 1 for o in outputs):
            generated = sum(o["completion_tokens"] - 1 for o in outputs)
            # A final verification can accept up to K tokens past max_tokens.
            # Retain the discrepancy for inspection. Larger deltas suggest unrelated traffic.
            extra = spec["accepted"] + spec["drafts"] - generated
            result["counter_excess_tokens"] = extra
            k = len(result["per_position_pct"])
            if 0 <= extra <= len(outputs) * k:
                result["step_ms"] = 1000 * sum(o["decode_s"] for o in outputs) / spec["drafts"]
    result["valid"] = all(not o["repeated"] and o.get("needles_found", 3) == 3 for o in outputs)
    return result


def compare_coding(reference, candidate):
    """Require identical token IDs across every repeat and matching prompts."""

    def hashes(config):
        result = {}
        for row in config["coding"]["tps"]["rounds"]:
            for output in row["requests"]:
                result.setdefault(output["task"], set()).add(
                    (output["prompt_sha256"], output["token_sha256"])
                )
        return result

    left, right = hashes(reference), hashes(candidate)
    return {
        task: len(left.get(task, set())) == 1
        and left[task] == right.get(task)
        and all(digest for _, digest in left[task])
        for task, _ in CODE_TASKS
    }


def measure_round(args, base_url, model, name, r):
    concurrency = int(name[1:]) if name in ("c4", "c8") else None

    def request(
        task, prompt, limit, temperature=0.0, seed=42, system=False, effort="none", first_event=None
    ):
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": CODE_SYSTEM})
        output = stream_chat(
            base_url,
            model,
            messages,
            max_tokens=limit,
            temperature=temperature,
            seed=seed,
            reasoning_effort=effort,
            timeout=600,
            ignore_eos=name != "long" or args.fixed_long,
            first_event=first_event,
        )
        output.update(task=task, seed=seed)
        return output

    warm = r < 0
    nonce = f"{args.seed:08d}-{r + 1:05d}"
    if name in ("prefill", "long", "mixed"):
        length = args.long_tokens if name == "long" else args.prefill_tokens
        needles = None
        if name == "long":
            needles = [
                (key, hashlib.sha256(f"{nonce}-{key}".encode()).hexdigest()[:10].upper())
                for key in ("ALPHA", "BETA", "GAMMA")
            ]
        prompt = sized_prompt(base_url, model, length, name + nonce, needles)
    prefill_before = before = fetch_spec_metrics(base_url)
    wall = None
    if name == "coding":
        outputs = [
            request(task, prompt, 32 if warm else args.tokens, system=True)
            for task, prompt in CODE_TASKS
        ]
    elif name == "sampled":
        outputs = [
            request(
                f"sample-{i}",
                p,
                32 if warm else args.tokens,
                0.6,
                100 + r * 10 + i,
                effort="high",
            )
            for i, p in enumerate(SAMPLED_PROMPTS)
        ]
    elif name == "mixed":
        # Start a separate long prefill as soon as coding starts streaming.
        started = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            chat = pool.submit(
                request,
                "active-chat",
                CODE_TASKS[0][1],
                args.tokens,
                system=True,
                first_event=started,
            )
            chat.add_done_callback(lambda _, event=started: event.set())
            if not started.wait(timeout=600) or chat.done():
                chat.result()
                raise RuntimeError("Coding stream not active at prefill launch")
            # The coding prompt can be cached. Isolate the subsequent prefill.
            prefill_before = fetch_spec_metrics(base_url)
            prefill = request("overlapping-prefill", prompt, 16)
            if prefill["prompt_tokens"] != length or prefill["cached_tokens"]:
                raise ValueError("Unexpected length or cache hit during mixed prefill")
            outputs = [chat.result(), prefill]
    elif concurrency:

        def one(i):
            p = f"[req={concurrency}-{nonce}-{i}] {CONC_PROMPTS[i % len(CONC_PROMPTS)]}"
            return request(
                f"req-{i}",
                p,
                32 if warm else args.concurrent_tokens,
                0.6,
                1000 + r * 100 + concurrency * 10 + i,
            )

        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            outputs = list(pool.map(one, range(concurrency)))
        wall = time.perf_counter() - start
    else:
        o = request(name, prompt, args.long_output_tokens if needles else 16)
        if o["prompt_tokens"] != length or o["cached_tokens"]:
            raise ValueError(
                f"Expected {length} uncached tokens, got {o['prompt_tokens']} cached={o['cached_tokens']}"
            )
        if needles:
            o["needles_found"] = sum(code in o["text"] for _, code in needles)
        outputs = [o]
    after = fetch_spec_metrics(base_url)
    if (
        name in ("long", "prefill", "mixed")
        and prefill_before
        and after
        and "cached" in prefill_before
        and "cached" in after
    ):
        cached = after["cached"] - prefill_before["cached"]
        outputs[-1]["cached_tokens"] = cached
        if cached != 0:
            raise ValueError(f"Unexpected cached token delta for {name}: {cached}")
    if warm:
        return None
    for o in outputs:
        del o["text"]
    row = summarize_round(outputs, before, after, wall)
    if name == "long" and not args.fixed_long:
        row["valid"] &= outputs[0]["finish_reason"] == "stop"
    if name == "mixed":
        row["tps"] = outputs[0]["decode_tps"]
        row["ttft_ms"] = outputs[1]["ttft_s"] * 1000
        row.pop("step_ms", None)
    if name == "prefill":
        row["tps"] = outputs[0]["prefill_tps"]
        row.pop("step_ms", None)
    return row


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out)
    data = json.loads(out.read_text()) if out.exists() else {"configs": []}
    if args.compare:
        refs = [c for c in data["configs"] if c["label"] == args.compare]
        if (
            len(refs) != 1
            or "coding" not in args.workloads
            or not refs[0].get("valid")
            or "rounds" not in refs[0].get("coding", {}).get("tps", {})
        ):
            raise ValueError("Need a unique valid reference with per-request coding measurements")
    base_url = args.base_url.rstrip("/")
    model = get_json(f"{base_url}/models")["data"][0]["id"]
    print(f"Benchmarking {args.label}, {model}, n={args.runs}", flush=True)
    result = {
        "label": args.label,
        "model": model,
        "runs": args.runs,
        "schema": 2,
        "settings": {k: v for k, v in vars(args).items() if k not in {"out", "base_url"}},
        "concurrency": {},
        "valid": True,
    }

    for name in args.workloads:
        length = args.long_tokens if name == "long" else args.prefill_tokens
        rounds = []
        concurrency = int(name[1:]) if name in ("c4", "c8") else None
        for r in range(0 if args.no_warmup else -1, args.runs):
            try:
                row = measure_round(args, base_url, model, name, r)
            except (OSError, ValueError, RuntimeError) as exc:
                # Preserve earlier rounds. Do not include raw server responses or URLs in the file.
                print(f"{name} round {r + 1} failed: {exc}", flush=True)
                result["valid"] = False
                result.setdefault("errors", []).append(
                    {"workload": name, "round": r + 1, "error": type(exc).__name__}
                )
                break
            if row is None:
                continue
            rounds.append(row)
            summary = f"{name} {r + 1}: {row['tps']:.2f} tok/s, valid={row['valid']}"
            if (needles_present := row["requests"][0].get("needles_found")) is not None:
                summary += f", needles={needles_present}/3"
            print(summary, flush=True)
        valid = [row for row in rounds if row["valid"]]
        result["valid"] &= len(valid) == len(rounds)
        stats = summarize([row["tps"] for row in valid])
        print(f"{name}: median={stats['median']}, mean={stats['mean']}, CI ±{stats['ci95']}", flush=True)
        stats["rounds"] = rounds
        if concurrency:
            result["concurrency"][str(concurrency)] = stats
        elif name == "mixed":
            result["mixed"] = {
                "active_chat_tps": stats,
                "prefill_ttft_ms": summarize([row["ttft_ms"] for row in valid]),
            }
            for field in ("p95_stream_gap_ms", "max_stream_gap_ms"):
                result["mixed"][field] = summarize([row["requests"][0][field] for row in valid])
        elif name == "prefill":
            result["prefill_32k" if length == 32768 else f"prefill_{length}"] = stats
        else:
            key = name if name != "long" else ("decode_41k" if length == 40960 else f"decode_{length}")
            result[key] = {
                "tps": stats,
                "ttft_ms": summarize([row["ttft_ms"] for row in valid]),
                "step_ms": summarize([row["step_ms"] for row in valid if row["step_ms"] is not None]),
                "acceptance_pct": summarize(
                    [row["spec"]["acceptance_pct"] for row in valid if row["spec"]]
                ),
            }
            if name == "long":
                result[key]["needles_found"] = [row["requests"][0]["needles_found"] for row in rounds]
    if args.compare:
        result["comparison"] = compare_coding(refs[0], result)
        result["valid"] &= all(result["comparison"].values())
        print("Greedy token matches", result["comparison"])
    data["configs"].append(result)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--compare", help="Check greedy token hashes against a label already in --out")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--no-warmup", action="store_true", help="Skip the warmup round for cold checks")
    ap.add_argument(
        "--seed", type=int, default=42, help="Seed for matched document and concurrency prompts"
    )
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--concurrent-tokens", type=int, default=256)
    ap.add_argument(
        "--long-output-tokens", type=int, default=1024, help="Generation budget for retrieval"
    )
    ap.add_argument("--fixed-long", action="store_true", help="Ignore EOS for fixed-length long decode")
    ap.add_argument("--prefill-tokens", type=int, default=32768)
    ap.add_argument("--long-tokens", type=int, default=40960)
    workloads = ["coding", "sampled", "c4", "c8", "prefill", "long"]
    ap.add_argument("--workloads", nargs="+", choices=[*workloads, "mixed"], default=workloads)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.workloads) != len(set(args.workloads)):
        ap.error("Each workload can only be selected once")
    if args.runs < 1 or min(args.tokens, args.concurrent_tokens, args.long_output_tokens) < 2:
        ap.error("Require at least one run and two output tokens")
    if not run_benchmark(args)["valid"]:
        raise SystemExit("Quality gate failed. Invalid rounds were saved and excluded from summaries.")

#!/usr/bin/env python3
"""5-run statistical benchmark suite for Inkling 2 Mini on single DGX Spark.

Runs N=5 measured repeats for every workload and computes sample mean,
sample variance, sample std, and 95% Student-t confidence intervals.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import statistics
import time
import uuid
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
    mean = statistics.fmean(samples)
    if n < 2:
        return {"n": n, "mean": mean, "variance": 0.0, "std": 0.0, "ci95": 0.0, "samples": samples}
    var = statistics.variance(samples)
    std = math.sqrt(var)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    ci95 = t_crit * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "variance": var,
        "std": std,
        "ci95": ci95,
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
    names_to_keys = {v: k for k, v in SPEC_COUNTERS.items()}
    out = {k: 0.0 for k in SPEC_COUNTERS}
    found = False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE.match(line.strip())
        if not m:
            continue
        k = names_to_keys.get(m.group(1))
        if k is not None:
            val = float(m.group(3))
            if math.isfinite(val):
                out[k] += val
                found = True
    return out if found else None


def spec_delta(before: dict[str, float] | None, after: dict[str, float] | None) -> dict[str, float] | None:
    if not before or not after:
        return None
    d = {k: max(0.0, after[k] - before[k]) for k in SPEC_COUNTERS}
    if d["draft"] > 0:
        d["acceptance_pct"] = 100.0 * d["accepted"] / d["draft"]
    if d["drafts"] > 0:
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
    timeout: float = 300.0,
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
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    req = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    pieces: list[str] = []
    usage: dict[str, Any] | None = None
    with urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if "error" in ev:
                raise RuntimeError(f"Stream error: {ev['error']}")
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                txt = ""
                for f in ("reasoning", "reasoning_content", "content"):
                    v = delta.get(f)
                    if isinstance(v, str) and v:
                        txt += v
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    pieces.append(txt)
    t1 = time.perf_counter()
    assert usage is not None
    if first_t is None:
        first_t = t1
    if last_t is None:
        last_t = t1
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    ttft = first_t - t0
    span = max(1e-9, last_t - first_t)
    decode_tps = max(0, ct - 1) / span if ct > 1 else 0.0
    prefill_tps = pt / ttft if ttft > 0 else 0.0
    text = "".join(pieces)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def make_filler_prompt(approx_tokens: int, nonce: str, needles: list[tuple[str, str]] | None = None) -> str:
    base_para = (
        "Distributed systems achieve fault tolerance through state machine replication, "
        "quorum consensus protocols, write-ahead logging, and deterministic recovery. "
        "Careful memory layout and batched scheduling minimize tail latency under mixed load. "
    )
    n_paras = max(1, approx_tokens // 38)
    parts = [f"Session ID: {nonce}.\n"]
    positions = {}
    if needles:
        for idx, (k, v) in enumerate(needles):
            pos = int((idx + 1) * n_paras / (len(needles) + 1))
            positions[pos] = f"\nIMPORTANT RECORD: The secret verification code for {k} is {v}.\n"
    for i in range(n_paras):
        parts.append(f"[Block {i:04d} {nonce[:6]}] {base_para}")
        if i in positions:
            parts.append(positions[i])
    if needles:
        parts.append(
            "\nReturn all three secret verification codes (ALPHA, BETA, GAMMA) verbatim in a single line, "
            "followed by a concise technical explanation of consensus protocols."
        )
    else:
        parts.append("\nSummarize the key systems theme in one word.")
    return "".join(parts)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    n_runs = args.runs
    base_url = args.base_url.rstrip("/")
    model = get_json(f"{base_url}/models")["data"][0]["id"]
    print(f"Benchmarking label={args.label} runs={n_runs} model={model} url={base_url}", flush=True)

    # Warmup
    print("  warmup...", flush=True)
    stream_chat(
        base_url, model,
        [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": CODE_TASKS[0][1]}],
        max_tokens=128, temperature=0.0, reasoning_effort="none",
    )

    # 1. Coding suite (4 tasks x N runs, greedy temp=0, 512 tok, reasoning=none)
    print(f"\n[1/5] Coding suite (4 tasks x {n_runs} runs, greedy, 512 tok)", flush=True)
    for _, prompt in CODE_TASKS:
        stream_chat(
            base_url, model,
            [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": prompt}],
            max_tokens=16, temperature=0.0, seed=42, ignore_eos=True, reasoning_effort="none",
        )
    coding_run_tps: list[float] = []
    coding_run_step_ms: list[float] = []
    coding_run_ttft_ms: list[float] = []
    coding_run_acc: list[float] = []
    for r in range(n_runs):
        m0 = fetch_spec_metrics(base_url)
        task_tps = []
        task_ttft = []
        for _, prompt in CODE_TASKS:
            res = stream_chat(
                base_url, model,
                [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": prompt}],
                max_tokens=512, temperature=0.0, seed=42, ignore_eos=True, reasoning_effort="none",
            )
            task_tps.append(res["decode_tps"])
            task_ttft.append(res["ttft_s"] * 1000.0)
        m1 = fetch_spec_metrics(base_url)
        sd = spec_delta(m0, m1) or {}
        run_tps = statistics.fmean(task_tps)
        run_ttft = statistics.fmean(task_ttft)
        mean_len = sd.get("mean_accepted_len", 1.0)
        step_ms = 1000.0 * mean_len / run_tps if run_tps > 0 else 0.0
        coding_run_tps.append(run_tps)
        coding_run_step_ms.append(step_ms)
        coding_run_ttft_ms.append(run_ttft)
        coding_run_acc.append(sd.get("acceptance_pct", 0.0))
        print(
            f"  run {r+1}/{n_runs}: {run_tps:.2f} tok/s | step={step_ms:.1f} ms | "
            f"ttft={run_ttft:.1f} ms | acc={sd.get('acceptance_pct', 0.0):.1f}%",
            flush=True,
        )
    coding_stats = summarize(coding_run_tps)
    coding_step_stats = summarize(coding_run_step_ms)
    coding_ttft_stats = summarize(coding_run_ttft_ms)
    coding_acc_stats = summarize(coding_run_acc)
    print(
        f"  => Coding: {coding_stats['mean']:.2f} ± {coding_stats['ci95']:.2f} tok/s "
        f"(var={coding_stats['variance']:.2f}, std={coding_stats['std']:.2f}) | "
        f"step={coding_step_stats['mean']:.1f} ± {coding_step_stats['ci95']:.1f} ms",
        flush=True,
    )

    # 2. Sampled decode (3 prompts x N runs, temp=0.6, 512 tok, reasoning=high)
    print(f"\n[2/5] Sampled decode (3 prompts x {n_runs} runs, temp=0.6, 512 tok, reasoning=high)", flush=True)
    sampled_run_tps: list[float] = []
    for r in range(n_runs):
        ptps = []
        for idx, prompt in enumerate(SAMPLED_PROMPTS):
            res = stream_chat(
                base_url, model,
                [{"role": "user", "content": prompt}],
                max_tokens=512, temperature=0.6, seed=100 + r * 10 + idx,
                ignore_eos=True, reasoning_effort="high",
            )
            ptps.append(res["decode_tps"])
        run_tps = statistics.fmean(ptps)
        sampled_run_tps.append(run_tps)
        print(f"  run {r+1}/{n_runs}: {run_tps:.2f} tok/s (prompts={[round(x, 1) for x in ptps]})", flush=True)
    sampled_stats = summarize(sampled_run_tps)
    print(
        f"  => Sampled: {sampled_stats['mean']:.2f} ± {sampled_stats['ci95']:.2f} tok/s "
        f"(var={sampled_stats['variance']:.2f}, std={sampled_stats['std']:.2f})",
        flush=True,
    )

    # 3. Concurrent throughput (4-req and 8-req x N runs, 256 tok, temp=0.6)
    print(f"\n[3/5] Concurrent throughput (4-req & 8-req x {n_runs} runs, 256 tok, temp=0.6)", flush=True)
    conc_stats: dict[str, dict[str, Any]] = {}
    for conc in (4, 8):
        samples = []
        for r in range(n_runs):
            def _one(i: int, run_idx: int = r, c: int = conc) -> dict[str, Any]:
                prompt = f"[req={run_idx}-{i}-{uuid.uuid4().hex[:6]}] {CONC_PROMPTS[i % len(CONC_PROMPTS)]}"
                return stream_chat(
                    base_url, model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=256, temperature=0.6, seed=1000 + run_idx * 100 + c * 10 + i,
                    ignore_eos=True, reasoning_effort="none",
                )
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                outs = list(ex.map(_one, range(conc)))
            wall = time.perf_counter() - t0
            total_tok = sum(o["completion_tokens"] for o in outs)
            agg_tps = total_tok / wall
            samples.append(agg_tps)
            print(f"  {conc}-req run {r+1}/{n_runs}: {agg_tps:.2f} tok/s ({total_tok} tok in {wall:.2f}s)", flush=True)
        st = summarize(samples)
        conc_stats[str(conc)] = st
        print(
            f"  => {conc}-req: {st['mean']:.2f} ± {st['ci95']:.2f} tok/s "
            f"(var={st['variance']:.2f}, std={st['std']:.2f})",
            flush=True,
        )

    # 4. Warmed prefill (~32K actual tokens, 1 warmup + N measured runs)
    print(f"\n[4/5] Warmed prefill (~32K tokens, 1 warmup + {n_runs} runs)", flush=True)
    pf_samples: list[float] = []
    pf_pts: list[int] = []
    for rep in range(n_runs + 1):
        p = make_filler_prompt(25000, uuid.uuid4().hex)
        res = stream_chat(
            base_url, model,
            [{"role": "user", "content": p}],
            max_tokens=16, temperature=0.0, ignore_eos=True, reasoning_effort="none",
        )
        if rep > 0:
            pf_samples.append(res["prefill_tps"])
            pf_pts.append(res["prompt_tokens"])
            print(f"  run {rep}/{n_runs}: {res['prefill_tps']:.1f} tok/s (pt={res['prompt_tokens']})", flush=True)
    pf_stats = summarize(pf_samples)
    pf_stats["mean_prompt_tokens"] = round(statistics.fmean(pf_pts))
    print(
        f"  => Prefill 32K: {pf_stats['mean']:.1f} ± {pf_stats['ci95']:.1f} tok/s "
        f"(var={pf_stats['variance']:.1f}, std={pf_stats['std']:.1f})",
        flush=True,
    )

    # 5. Long-context decode (~41K actual tokens, N runs, 256 tok, temp=0)
    print(f"\n[5/5] Long-context decode (~41K tokens, {n_runs} runs, 256 tok, temp=0)", flush=True)
    needles = [("ALPHA", "QUARTZ-4819"), ("BETA", "COPPER-7302"), ("GAMMA", "COBALT-9154")]
    long_tps: list[float] = []
    long_step_ms: list[float] = []
    long_acc: list[float] = []
    long_needles: list[int] = []
    for r in range(n_runs):
        long_prompt = make_filler_prompt(32000, uuid.uuid4().hex, needles=needles)
        m0 = fetch_spec_metrics(base_url)
        res = stream_chat(
            base_url, model,
            [{"role": "user", "content": long_prompt}],
            max_tokens=256, temperature=0.0, seed=42, ignore_eos=True, reasoning_effort="none",
        )
        m1 = fetch_spec_metrics(base_url)
        sd = spec_delta(m0, m1) or {}
        found = sum(1 for _, code in needles if code in res["text"])
        mean_len = sd.get("mean_accepted_len", 1.0)
        step_ms = 1000.0 * mean_len / res["decode_tps"] if res["decode_tps"] > 0 else 0.0
        long_tps.append(res["decode_tps"])
        long_step_ms.append(step_ms)
        long_acc.append(sd.get("acceptance_pct", 0.0))
        long_needles.append(found)
        print(
            f"  run {r+1}/{n_runs}: {res['decode_tps']:.2f} tok/s | step={step_ms:.1f} ms | "
            f"acc={sd.get('acceptance_pct', 0.0):.1f}% | pt={res['prompt_tokens']} | needles={found}/3",
            flush=True,
        )
    long_tps_stats = summarize(long_tps)
    long_step_stats = summarize(long_step_ms)
    long_acc_stats = summarize(long_acc)
    print(
        f"  => Decode 41K: {long_tps_stats['mean']:.2f} ± {long_tps_stats['ci95']:.2f} tok/s "
        f"(var={long_tps_stats['variance']:.2f}, std={long_tps_stats['std']:.2f}) | "
        f"step={long_step_stats['mean']:.1f} ± {long_step_stats['ci95']:.1f} ms | "
        f"needles={sum(long_needles)}/{3 * n_runs}",
        flush=True,
    )

    result = {
        "label": args.label,
        "model": model,
        "runs": n_runs,
        "coding": {
            "tps": coding_stats,
            "step_ms": coding_step_stats,
            "ttft_ms": coding_ttft_stats,
            "acceptance_pct": coding_acc_stats,
        },
        "sampled": {"tps": sampled_stats},
        "concurrency": conc_stats,
        "prefill_32k": pf_stats,
        "decode_41k": {
            "tps": long_tps_stats,
            "step_ms": long_step_stats,
            "acceptance_pct": long_acc_stats,
            "needles_found": long_needles,
        },
    }
    if args.out:
        out_path = Path(args.out)
        data = json.loads(out_path.read_text()) if out_path.exists() else {"configs": []}
        data["configs"] = [c for c in data["configs"] if c["label"] != args.label]
        data["configs"].append(result)
        out_path.write_text(json.dumps(data, indent=2) + "\n")
        print(f"\nSaved results to {out_path}", flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", required=True)
    run_benchmark(ap.parse_args())

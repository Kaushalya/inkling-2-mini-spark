"""Measure sustained generation on an isolated DFlash2 server, one request at a time.

Run from the repository root with python3 -m scripts.bench_generation.
"""

import argparse
import ast
import itertools
import json
import statistics
import time
from pathlib import Path

from scripts.bench_5x import (
    CODE_SYSTEM,
    CODE_TASKS,
    fetch_spec_metrics,
    get_json,
    spec_delta,
    stream_chat,
)

TASKS = dict(
    CODE_TASKS
    + [
        (
            "python_scheduler",
            (
                "Build a complete Python 3 standard-library discrete-event job scheduler. Support cron-like "
                "schedules, priorities, retries with backoff, concurrency groups, persistent JSON snapshots, "
                "a controllable virtual clock and a command-line interface. Include a comprehensive unittest "
                "suite with 30 distinct test cases covering timing, invalid input, fairness and recovery. "
                "Return one runnable file with the implementation first, then the tests."
            ),
        ),
        (
            "rust_store",
            (
                "Implement a complete embedded transactional key-value database in Rust using only std. "
                "Support transactions, snapshot readers, an append-only checksummed write-ahead log, "
                "restart recovery, atomic compaction and an interactive CLI with useful errors. Include "
                "20 meaningful unit and integration tests covering edge cases and crash recovery. "
                "Return one runnable Rust source file with the implementation first and tests last."
            ),
        ),
    ]
)


def window_summary(start, end, final):
    """Measure whole verification batches. Never assume that one SSE event is one step."""
    count = end["count"] - start["count"]
    seconds = end["elapsed"] - start["elapsed"]
    if count <= 0 or seconds <= 0:
        raise ValueError("Non-increasing window")
    delta = spec_delta(start["metrics"], end["metrics"])
    aligned = False
    if delta:
        excess = delta["accepted"] + delta["drafts"] - count
        k = sum(key.startswith("pos_") for key in delta)
        aligned = 0 <= excess <= (k if final else 0)
    return {
        "start": start["count"],
        "end": end["count"],
        "seconds": seconds,
        "tok_s": count / seconds,
        "steps": delta["drafts"] if aligned else None,
        "tokens_per_step": count / delta["drafts"] if aligned else None,
        "step_ms": 1000 * seconds / delta["drafts"] if aligned else None,
        "acceptance_pct": delta["acceptance_pct"] if aligned else None,
        "answer_chars": end["answer_chars"] - start["answer_chars"],
        "reasoning_chars": end["reasoning_chars"] - start["reasoning_chars"],
    }


def measure(url, model, task, limit, window, thinking_budget=None):
    # Snapshots are taken at the first streaming boundary at or after each threshold.
    # Keep raw counts to spot delivery/metrics skew or unrelated traffic.
    before = fetch_spec_metrics(url)
    marks = [{"count": 1, "elapsed": 0, "metrics": before, "answer_chars": 0, "reasoning_chars": 0}]
    answer = reasoning = 0
    last = None
    first_answer = None

    def observe(count, elapsed, txt, reason):
        nonlocal answer, reasoning, last, first_answer
        if first_answer is None and txt.strip():
            first_answer = (count, elapsed)
        answer += len(txt)
        reasoning += len(reason)
        last = {"count": count, "elapsed": elapsed, "answer_chars": answer, "reasoning_chars": reasoning}
        if count == 1:
            marks[0].update(last)
        if count >= len(marks) * window and count < limit:
            start = time.perf_counter()
            metrics = fetch_spec_metrics(url)
            marks.append(dict(last, metrics=metrics, poll_ms=1000 * (time.perf_counter() - start)))

    messages = [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": TASKS[task]}]
    out = stream_chat(
        url,
        model,
        messages,
        max_tokens=limit,
        temperature=0,
        ignore_eos=False,
        reasoning_effort="none",
        timeout=600,
        on_tokens=observe,
        thinking_budget=thinking_budget,
    )
    after = fetch_spec_metrics(url)
    if out["first_count"] != 1 or last is None:
        raise ValueError("Expected the first event to contain exactly the initial token")
    if last["count"] == marks[-1]["count"]:
        marks.pop()
    marks.append(dict(last, metrics=after))
    windows = [window_summary(a, b, b is marks[-1]) for a, b in itertools.pairwise(marks)]
    overall = window_summary(marks[0], marks[-1], True)
    text = out.pop("text")
    out["first_answer_count"] = first_answer[0] if first_answer else None
    out["first_answer_s"] = out["ttft_s"] + first_answer[1] if first_answer else None
    out["complete"] = out["finish_reason"] == "stop"
    out["valid"] = (
        bool(text.strip()) and not out["repeated"] and out["finish_reason"] in ("stop", "length")
    )
    if task.startswith("python_") and out["finish_reason"] == "stop":
        try:
            module = ast.parse(text)
            out["parse_ok"] = True
            out["test_definitions"] = sum(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test")
                for node in ast.walk(module)
            )
        except SyntaxError:
            out["parse_ok"] = False
            out["valid"] = False
    out.update(task=task, windows=windows, boundaries=marks, overall=overall)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument(
        "--thinking-budget", type=int, help="Optional vLLM request-level thinking_token_budget"
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if min(args.tokens, args.window) < 16 or args.runs < 1:
        parser.error("Require a positive repeat count and at least 16 tokens per window and request")
    if args.thinking_budget is not None and not 0 <= args.thinking_budget < args.tokens:
        parser.error("--thinking-budget must be nonnegative and smaller than --tokens")
    url = args.base_url.rstrip("/")
    model = get_json(url + "/models")["data"][0]["id"]
    stream_chat(
        url,
        model,
        [{"role": "user", "content": "Write a Python function to reverse a list."}],
        max_tokens=64,
        temperature=0,
        reasoning_effort="none",
    )
    data = {
        "label": args.label,
        "model": model,
        "tokens": args.tokens,
        "window": args.window,
        "thinking_budget": args.thinking_budget,
        "tasks": args.tasks,
        "runs": args.runs,
        "requests": [],
    }
    for r in range(args.runs):
        for task in args.tasks:
            row = measure(url, model, task, args.tokens, args.window, args.thinking_budget)
            row["round"] = r + 1
            data["requests"].append(row)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)
            aligned = sum(w["steps"] is not None for w in row["windows"])
            latency = row["first_answer_s"]
            visible = f"answer at {latency:.2f}s" if latency is not None else "no visible answer"
            print(
                f"{task} {row['completion_tokens']} {row['finish_reason']} "
                f"{row['decode_tps']:.2f} tok/s, {visible}, aligned={aligned}/{len(row['windows'])}",
                flush=True,
            )
    rows = data["requests"]
    visible_count = sum(r["first_answer_s"] is not None for r in rows)
    finished = sum(r["complete"] and r["valid"] for r in rows)
    rate = statistics.median(r["decode_tps"] for r in rows)
    print(f"Median {rate:.2f} tok/s including reasoning across all {len(rows)} requests")
    print(
        f"Visible answers {visible_count}/{len(rows)}, passed checks and stopped {finished}/{len(rows)}"
    )
    if any(not r["valid"] for r in rows):
        raise SystemExit("Missing or invalid answers retained for diagnostics")


if __name__ == "__main__":
    main()

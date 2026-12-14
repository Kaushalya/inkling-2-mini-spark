#!/usr/bin/env python3
"""Starter accuracy and KL-divergence evaluation harness for Inkling 2 Mini profiles.

Runs HumanEval+, MBPP+, CRUXEval-O, CRUXEval-I, IFEval, and teacher-forced KL probes
against an OpenAI-compatible vLLM server (e.g., launched via ./serve.sh <profile>).

Run inside the uv-managed environment:
    uv run python -m scripts.eval_accuracy --label lossless --out-dir eval_results/lossless
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.eval_metrics import (
    extract_cruxeval_answer,
    extract_python_code,
    grade_cruxeval_input,
    grade_cruxeval_output,
    sha256_text,
)

ALL_TASKS = ("humaneval", "mbpp", "cruxeval_o", "cruxeval_i", "ifeval", "kl")

CODE_SYSTEM = (
    "You are an expert Python programmer. Output only valid, self-contained Python 3 code "
    "inside a single ```python code block with no explanatory prose."
)

CRUX_OUTPUT_PROMPT = """\
You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({inp}) == ??
[/PYTHON]
[ANSWER]
"""

CRUX_INPUT_PROMPT = """\
You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. Do NOT output any extra information. Provide your answer as a full assertion in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {out}
[/PYTHON]
[ANSWER]
"""


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 300.0,
    retries: int = 3,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = Request(url, data=data, headers=headers, method="POST" if data else "GET")
            with urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Request to {url} failed after {retries} attempts: {last_err}") from last_err


def detect_model(base_url: str) -> str:
    data = _http_json(f"{base_url.rstrip('/')}/models", timeout=30.0)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned from {base_url}/models")
    return str(models[0]["id"])


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
    }
    if reasoning_effort is not None:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if thinking_budget is not None:
        payload["thinking_token_budget"] = thinking_budget

    t0 = time.perf_counter()
    resp = _http_json(f"{base_url.rstrip('/')}/chat/completions", payload, timeout=timeout)
    latency_s = time.perf_counter() - t0
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = resp.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": latency_s,
    }


def _select_ids(all_ids: list[str], limit: int, seed: int) -> list[str]:
    if limit <= 0 or limit >= len(all_ids):
        return list(all_ids)
    rng = random.Random(seed)
    chosen = set(rng.sample(all_ids, limit))
    return [tid for tid in all_ids if tid in chosen]


def _load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records[str(item["task_id"])] = item
    return records


def _run_concurrent_generation(
    task_name: str,
    work_items: list[tuple[str, list[dict[str, str]]]],
    cache_path: Path,
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str | None,
    thinking_budget: int | None,
    concurrency: int,
    timeout: float,
) -> dict[str, dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = _load_jsonl_cache(cache_path)
    pending = [(tid, msgs) for tid, msgs in work_items if tid not in cached]
    total = len(work_items)
    done_count = len(cached)
    if not pending:
        print(f"[{task_name}] Loaded {done_count}/{total} cached generations from {cache_path}")
        return cached

    print(
        f"[{task_name}] Generating {len(pending)} pending ({done_count}/{total} cached) "
        f"with concurrency={concurrency}, max_tokens={max_tokens}, reasoning_effort={reasoning_effort!r}"
    )
    lock = threading.Lock()
    t_start = time.perf_counter()
    new_tokens = 0
    completed_now = 0

    def worker(item: tuple[str, list[dict[str, str]]]) -> dict[str, Any]:
        tid, msgs = item
        out = chat_complete(
            base_url,
            model,
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
            timeout=timeout,
        )
        return {
            "task_id": tid,
            "content": out["content"],
            "reasoning_chars": len(out["reasoning"]),
            "answer_chars": len(out["content"]),
            "answer_sha256": sha256_text(out["content"].strip()),
            "finish_reason": out["finish_reason"],
            "prompt_tokens": out["prompt_tokens"],
            "completion_tokens": out["completion_tokens"],
            "latency_s": out["latency_s"],
        }

    with (
        cache_path.open("a", encoding="utf-8") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool,
    ):
        futures = [pool.submit(worker, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                cached[rec["task_id"]] = rec
                new_tokens += rec["completion_tokens"]
                completed_now += 1
                if completed_now % max(1, min(25, len(pending))) == 0 or completed_now == len(pending):
                    elapsed = time.perf_counter() - t_start
                    tps = new_tokens / elapsed if elapsed > 0 else 0.0
                    print(
                        f"  [{task_name}] {done_count + completed_now}/{total} "
                        f"({elapsed:.1f}s, {tps:.1f} tok/s agg)",
                        flush=True,
                    )
    return cached


def _prepare_evalplus_solution(raw_content: str, prompt: str, entry_point: str, dataset: str) -> str:
    from evalplus.sanitize import sanitize

    extracted = extract_python_code(raw_content)
    candidate = extracted
    if dataset == "humaneval" and f"def {entry_point}" not in candidate:
        candidate = prompt.rstrip() + "\n" + candidate
    sanitized = sanitize(candidate, entrypoint=entry_point)
    if sanitized and sanitized.strip():
        return sanitized
    return candidate


def _grade_evalplus_worker(args: tuple[str, dict[str, Any], str, dict[str, Any]]) -> tuple[str, bool, bool]:
    from evalplus.evaluate import check_correctness

    dataset, problem, solution, expected = args
    res = check_correctness(
        dataset=dataset,
        completion_id=0,
        problem=problem,
        solution=solution,
        expected_output=expected,
        base_only=False,
        fast_check=True,
    )
    base_pass = res["base"][0] == "pass"
    plus_pass = base_pass and (res["plus"][0] == "pass")
    return (problem["task_id"], base_pass, plus_pass)


def run_evalplus_task(
    dataset: str,
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    limit: int,
    seed: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    thinking_budget: int | None,
    concurrency: int,
    timeout: float,
) -> dict[str, Any]:
    from evalplus.data import (
        get_human_eval_plus,
        get_human_eval_plus_hash,
        get_mbpp_plus,
        get_mbpp_plus_hash,
    )
    from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS, get_groundtruth

    if dataset == "humaneval":
        problems = get_human_eval_plus()
        dataset_hash = get_human_eval_plus_hash()
        expected = get_groundtruth(problems, dataset_hash, [])
    elif dataset == "mbpp":
        problems = get_mbpp_plus()
        dataset_hash = get_mbpp_plus_hash()
        expected = get_groundtruth(problems, dataset_hash, MBPP_OUTPUT_NOT_NONE_TASKS)
    else:
        raise ValueError(f"Unsupported EvalPlus dataset: {dataset}")

    task_ids = _select_ids(list(problems.keys()), limit, seed)
    work_items: list[tuple[str, list[dict[str, str]]]] = []
    for tid in task_ids:
        prob = problems[tid]
        if dataset == "humaneval":
            user_prompt = (
                "Complete the following Python function. Include any needed imports and the full "
                f"function definition.\n\n```python\n{prob['prompt']}\n```"
            )
        else:
            user_prompt = (
                f"Write a Python function named `{prob['entry_point']}` to solve the following task.\n\n"
                f"{prob['prompt']}\n"
                "Return the complete Python solution inside a single ```python code block."
            )
        work_items.append(
            (
                tid,
                [
                    {"role": "system", "content": CODE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
            )
        )

    cache_path = out_dir / "generations" / f"{dataset}.jsonl"
    gens = _run_concurrent_generation(
        dataset,
        work_items,
        cache_path,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
        thinking_budget=thinking_budget,
        concurrency=concurrency,
        timeout=timeout,
    )

    print(f"[{dataset}] Grading {len(task_ids)} solutions with EvalPlus...", flush=True)
    grade_jobs = []
    solutions: dict[str, str] = {}
    for tid in task_ids:
        prob = problems[tid]
        sol = _prepare_evalplus_solution(
            gens[tid]["content"], prob["prompt"], prob["entry_point"], dataset
        )
        solutions[tid] = sol
        grade_jobs.append((dataset, prob, sol, expected[tid]))

    graded: dict[str, tuple[bool, bool]] = {}
    grade_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=grade_workers) as pool:
        for tid, base_pass, plus_pass in pool.map(_grade_evalplus_worker, grade_jobs):
            graded[tid] = (base_pass, plus_pass)

    items: dict[str, dict[str, Any]] = {}
    for tid in task_ids:
        g = gens[tid]
        base_pass, plus_pass = graded[tid]
        items[tid] = {
            "passed": plus_pass,
            "base_passed": base_pass,
            "plus_passed": plus_pass,
            "finish_reason": g["finish_reason"],
            "prompt_tokens": g["prompt_tokens"],
            "completion_tokens": g["completion_tokens"],
            "reasoning_chars": g["reasoning_chars"],
            "answer_chars": g["answer_chars"],
            "latency_s": g["latency_s"],
            "answer_sha256": sha256_text(solutions[tid].strip()),
        }

    base_ok = sum(1 for v in items.values() if v["base_passed"])
    plus_ok = sum(1 for v in items.values() if v["plus_passed"])
    n = len(items)
    print(
        f"[{dataset}] Result: base={base_ok}/{n} ({100 * base_ok / n:.2f}%), "
        f"plus={plus_ok}/{n} ({100 * plus_ok / n:.2f}%)",
        flush=True,
    )
    return {
        "task": dataset,
        "n": n,
        "base_pass": base_ok,
        "base_rate": base_ok / n if n else 0.0,
        "plus_pass": plus_ok,
        "plus_rate": plus_ok / n if n else 0.0,
        "items": items,
    }


def _grade_crux_worker(args: tuple[str, str, str, str, str]) -> tuple[str, bool, str, str]:
    tid, mode, code, raw_content, gold_output = args
    extracted = extract_cruxeval_answer(raw_content, mode)
    if mode == "output":
        ok, reason = grade_cruxeval_output(extracted, gold_output)
    else:
        ok, reason = grade_cruxeval_input(code, extracted, gold_output)
    return (tid, ok, reason, extracted)


def run_cruxeval_task(
    mode: str,
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    limit: int,
    seed: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    thinking_budget: int | None,
    concurrency: int,
    timeout: float,
) -> dict[str, Any]:
    from datasets import load_dataset

    task_name = f"cruxeval_{'o' if mode == 'output' else 'i'}"
    ds = load_dataset("cruxeval-org/cruxeval", split="test")
    by_id = {str(row["id"]): dict(row) for row in ds}
    task_ids = _select_ids(list(by_id.keys()), limit, seed)

    work_items: list[tuple[str, list[dict[str, str]]]] = []
    for tid in task_ids:
        row = by_id[tid]
        if mode == "output":
            prompt = CRUX_OUTPUT_PROMPT.format(code=row["code"], inp=row["input"])
        else:
            prompt = CRUX_INPUT_PROMPT.format(code=row["code"], out=row["output"])
        work_items.append((tid, [{"role": "user", "content": prompt}]))

    cache_path = out_dir / "generations" / f"{task_name}.jsonl"
    gens = _run_concurrent_generation(
        task_name,
        work_items,
        cache_path,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
        thinking_budget=thinking_budget,
        concurrency=concurrency,
        timeout=timeout,
    )

    print(f"[{task_name}] Grading {len(task_ids)} predictions...", flush=True)
    jobs = [
        (tid, mode, by_id[tid]["code"], gens[tid]["content"], by_id[tid]["output"])
        for tid in task_ids
    ]
    graded: dict[str, tuple[bool, str, str]] = {}
    grade_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=grade_workers) as pool:
        for tid, ok, reason, extracted in pool.map(_grade_crux_worker, jobs):
            graded[tid] = (ok, reason, extracted)

    items: dict[str, dict[str, Any]] = {}
    for tid in task_ids:
        g = gens[tid]
        ok, reason, extracted = graded[tid]
        items[tid] = {
            "passed": ok,
            "grade_reason": reason,
            "finish_reason": g["finish_reason"],
            "prompt_tokens": g["prompt_tokens"],
            "completion_tokens": g["completion_tokens"],
            "reasoning_chars": g["reasoning_chars"],
            "answer_chars": g["answer_chars"],
            "latency_s": g["latency_s"],
            "answer_sha256": sha256_text(extracted),
        }

    ok_count = sum(1 for v in items.values() if v["passed"])
    n = len(items)
    print(f"[{task_name}] Result: {ok_count}/{n} ({100 * ok_count / n:.2f}%)", flush=True)
    return {
        "task": task_name,
        "n": n,
        "pass": ok_count,
        "rate": ok_count / n if n else 0.0,
        "items": items,
    }


def run_ifeval_task(
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    limit: int,
    seed: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    thinking_budget: int | None,
    concurrency: int,
    timeout: float,
) -> dict[str, Any]:
    from instruction_following_eval.evaluation import (
        ensure_nltk_resource,
        get_examples,
        test_instruction_following,
    )

    ensure_nltk_resource()
    examples = get_examples()
    by_id = {str(ex["key"]): ex for ex in examples}
    task_ids = _select_ids(list(by_id.keys()), limit, seed)
    work_items = [(tid, [{"role": "user", "content": by_id[tid]["prompt"]}]) for tid in task_ids]

    cache_path = out_dir / "generations" / "ifeval.jsonl"
    gens = _run_concurrent_generation(
        "ifeval",
        work_items,
        cache_path,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
        thinking_budget=thinking_budget,
        concurrency=concurrency,
        timeout=timeout,
    )

    print(f"[ifeval] Grading {len(task_ids)} responses...", flush=True)
    items: dict[str, dict[str, Any]] = {}
    strict_inst_total = strict_inst_pass = 0
    loose_inst_total = loose_inst_pass = 0
    for tid in task_ids:
        ex = by_id[tid]
        g = gens[tid]
        resp_text = g["content"]
        strict_res = test_instruction_following(ex, resp_text, strict=True)
        loose_res = test_instruction_following(ex, resp_text, strict=False)
        strict_inst_total += len(strict_res.follow_instruction_list)
        strict_inst_pass += sum(1 for x in strict_res.follow_instruction_list if x)
        loose_inst_total += len(loose_res.follow_instruction_list)
        loose_inst_pass += sum(1 for x in loose_res.follow_instruction_list if x)
        items[tid] = {
            "passed": bool(strict_res.follow_all_instructions),
            "strict_passed": bool(strict_res.follow_all_instructions),
            "loose_passed": bool(loose_res.follow_all_instructions),
            "strict_instructions": list(strict_res.follow_instruction_list),
            "loose_instructions": list(loose_res.follow_instruction_list),
            "finish_reason": g["finish_reason"],
            "prompt_tokens": g["prompt_tokens"],
            "completion_tokens": g["completion_tokens"],
            "reasoning_chars": g["reasoning_chars"],
            "answer_chars": g["answer_chars"],
            "latency_s": g["latency_s"],
            "answer_sha256": g["answer_sha256"],
        }

    n = len(items)
    prompt_strict = sum(1 for v in items.values() if v["strict_passed"])
    prompt_loose = sum(1 for v in items.values() if v["loose_passed"])
    print(
        f"[ifeval] Result: prompt_strict={prompt_strict}/{n} ({100 * prompt_strict / n:.2f}%), "
        f"prompt_loose={prompt_loose}/{n} ({100 * prompt_loose / n:.2f}%), "
        f"inst_strict={strict_inst_pass}/{strict_inst_total} ({100 * strict_inst_pass / strict_inst_total:.2f}%)",
        flush=True,
    )
    return {
        "task": "ifeval",
        "n": n,
        "prompt_strict_pass": prompt_strict,
        "prompt_strict_rate": prompt_strict / n if n else 0.0,
        "prompt_loose_pass": prompt_loose,
        "prompt_loose_rate": prompt_loose / n if n else 0.0,
        "inst_strict_pass": strict_inst_pass,
        "inst_strict_total": strict_inst_total,
        "inst_strict_rate": strict_inst_pass / strict_inst_total if strict_inst_total else 0.0,
        "inst_loose_pass": loose_inst_pass,
        "inst_loose_total": loose_inst_total,
        "inst_loose_rate": loose_inst_pass / loose_inst_total if loose_inst_total else 0.0,
        "items": items,
    }


def _build_kl_probes(n_per_source: int = 16, seed: int = 42) -> list[tuple[str, str]]:
    """Build a deterministic multi-domain probe corpus (Python code + docstrings + instructions)."""
    from datasets import load_dataset
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from instruction_following_eval.evaluation import get_examples

    probes: list[tuple[str, str]] = []

    he = get_human_eval_plus()
    for tid in _select_ids(list(he.keys()), n_per_source, seed):
        p = he[tid]
        probes.append((f"he:{tid}", p["prompt"] + p["canonical_solution"]))

    mbpp = get_mbpp_plus()
    for tid in _select_ids(list(mbpp.keys()), n_per_source, seed + 1):
        p = mbpp[tid]
        probes.append((f"mbpp:{tid}", p["prompt"] + p["canonical_solution"]))

    crux = load_dataset("cruxeval-org/cruxeval", split="test")
    crux_by_id = {str(r["id"]): dict(r) for r in crux}
    for tid in _select_ids(list(crux_by_id.keys()), n_per_source, seed + 2):
        r = crux_by_id[tid]
        probes.append((f"crux:{tid}", f"{r['code']}\nassert f({r['input']}) == {r['output']}\n"))

    ife = get_examples()
    ife_by_id = {str(ex["key"]): ex for ex in ife}
    for tid in _select_ids(list(ife_by_id.keys()), n_per_source, seed + 3):
        probes.append((f"ife:{tid}", ife_by_id[tid]["prompt"]))

    return probes


def run_kl_probe_task(
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    n_per_source: int,
    top_logprobs: int,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    kl_path = out_dir / "kl_probes.json.gz"
    if kl_path.exists():
        print(f"[kl] Loaded cached KL probes from {kl_path}", flush=True)
        with gzip.open(kl_path, "rt", encoding="utf-8") as fh:
            saved = json.load(fh)
        return {
            "task": "kl",
            "n_probes": len(saved["probes"]),
            "n_positions": sum(len(p["positions"]) for p in saved["probes"].values()),
            "top_logprobs": saved.get("top_logprobs", top_logprobs),
            "kl_file": kl_path.name,
        }

    probes = _build_kl_probes(n_per_source=n_per_source, seed=seed)
    print(
        f"[kl] Collecting teacher-forced top-{top_logprobs} prompt logprobs over {len(probes)} probes...",
        flush=True,
    )
    t0 = time.perf_counter()
    saved_probes: dict[str, dict[str, Any]] = {}
    total_positions = 0

    for idx, (pid, text) in enumerate(probes, 1):
        payload = {
            "model": model,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_logprobs,
        }
        resp = _http_json(f"{base_url.rstrip('/')}/completions", payload, timeout=timeout)
        lp_data = resp["choices"][0].get("logprobs") or {}
        tokens = lp_data.get("tokens") or []
        token_lps = lp_data.get("token_logprobs") or []
        top_lps = lp_data.get("top_logprobs") or []
        if not tokens or not top_lps:
            raise RuntimeError(
                f"Server did not return prompt logprobs for {pid} (got keys {list(lp_data.keys())})"
            )

        # Exclude the last token if max_tokens=1 appended a generated token; keep prompt positions 1..P-1.
        prompt_len = int((resp.get("usage") or {}).get("prompt_tokens") or len(tokens))
        limit_idx = min(prompt_len, len(tokens), len(token_lps), len(top_lps))
        positions = []
        for pos in range(1, limit_idx):
            tlp = top_lps[pos]
            if not isinstance(tlp, dict) or not tlp:
                continue
            positions.append(
                {
                    "token": tokens[pos],
                    "token_logprob": float(token_lps[pos]) if token_lps[pos] is not None else None,
                    "top_logprobs": {str(k): float(v) for k, v in tlp.items()},
                }
            )
        saved_probes[pid] = {"probe_id": pid, "n_positions": len(positions), "positions": positions}
        total_positions += len(positions)
        if idx % 16 == 0 or idx == len(probes):
            elapsed = time.perf_counter() - t0
            print(
                f"  [kl] {idx}/{len(probes)} probes ({total_positions} token positions, {elapsed:.1f}s)",
                flush=True,
            )

    kl_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(kl_path, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "model": model,
                "top_logprobs": top_logprobs,
                "seed": seed,
                "probes": saved_probes,
            },
            fh,
        )
    print(f"[kl] Saved {total_positions} token distributions across {len(probes)} probes to {kl_path}")
    return {
        "task": "kl",
        "n_probes": len(saved_probes),
        "n_positions": total_positions,
        "top_logprobs": top_logprobs,
        "kl_file": kl_path.name,
    }


def _task_token_stats(items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {}
    comp = [int(v.get("completion_tokens", 0)) for v in items.values()]
    lat = [float(v.get("latency_s", 0.0)) for v in items.values()]
    trunc = sum(1 for v in items.values() if v.get("finish_reason") == "length")
    return {
        "mean_completion_tokens": statistics.fmean(comp),
        "median_completion_tokens": statistics.median(comp),
        "total_completion_tokens": sum(comp),
        "truncated_count": trunc,
        "truncated_rate": trunc / len(items),
        "mean_latency_s": statistics.fmean(lat),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--label", required=True, help="Profile label (e.g., lossless, tuned, mxfp8, nvfp4)")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for cached outputs & results.json")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(ALL_TASKS),
        choices=[*ALL_TASKS, "all"],
        help="Subset of tasks to run (default: all starter tasks)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Deterministic max problems per generative task (0 = full dataset)",
    )
    parser.add_argument("--kl-per-source", type=int, default=16, help="KL probes per domain (4 domains total)")
    parser.add_argument("--kl-top-logprobs", type=int, default=20, help="Top-K logprobs per position for KL")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent in-flight chat requests")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens per request")
    parser.add_argument(
        "--crux-max-tokens",
        type=int,
        default=0,
        help="Optional separate max_tokens for CRUXEval (0 = use --max-tokens)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="Optional chat_template_kwargs.reasoning_effort override (omit for model default)",
    )
    parser.add_argument("--thinking-budget", type=int, default=None, help="Optional thinking_token_budget")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    args = parser.parse_args(argv)

    tasks = list(ALL_TASKS) if "all" in args.tasks else list(dict.fromkeys(args.tasks))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = detect_model(args.base_url)
    print(f"=== Evaluating label={args.label} model={model} url={args.base_url} tasks={tasks} ===", flush=True)

    results_path = args.out_dir / "results.json"
    if results_path.exists():
        summary = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        summary = {"tasks": {}}

    summary.update(
        {
            "label": args.label,
            "model": model,
            "base_url": args.base_url,
            "settings": {
                "limit": args.limit,
                "max_tokens": args.max_tokens,
                "crux_max_tokens": args.crux_max_tokens or args.max_tokens,
                "temperature": args.temperature,
                "seed": args.seed,
                "reasoning_effort": args.reasoning_effort,
                "thinking_budget": args.thinking_budget,
                "concurrency": args.concurrency,
                "kl_per_source": args.kl_per_source,
                "kl_top_logprobs": args.kl_top_logprobs,
            },
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )

    t_all = time.perf_counter()
    for task in tasks:
        t0 = time.perf_counter()
        if task in ("humaneval", "mbpp"):
            res = run_evalplus_task(
                task,
                args.out_dir,
                base_url=args.base_url,
                model=model,
                limit=args.limit,
                seed=args.seed,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                thinking_budget=args.thinking_budget,
                concurrency=args.concurrency,
                timeout=args.timeout,
            )
            res["token_stats"] = _task_token_stats(res["items"])
        elif task in ("cruxeval_o", "cruxeval_i"):
            mode = "output" if task == "cruxeval_o" else "input"
            res = run_cruxeval_task(
                mode,
                args.out_dir,
                base_url=args.base_url,
                model=model,
                limit=args.limit,
                seed=args.seed,
                max_tokens=args.crux_max_tokens or args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                thinking_budget=args.thinking_budget,
                concurrency=args.concurrency,
                timeout=args.timeout,
            )
            res["token_stats"] = _task_token_stats(res["items"])
        elif task == "ifeval":
            res = run_ifeval_task(
                args.out_dir,
                base_url=args.base_url,
                model=model,
                limit=args.limit,
                seed=args.seed,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                thinking_budget=args.thinking_budget,
                concurrency=args.concurrency,
                timeout=args.timeout,
            )
            res["token_stats"] = _task_token_stats(res["items"])
        elif task == "kl":
            res = run_kl_probe_task(
                args.out_dir,
                base_url=args.base_url,
                model=model,
                n_per_source=args.kl_per_source,
                top_logprobs=args.kl_top_logprobs,
                seed=args.seed,
                timeout=args.timeout,
            )
        else:
            raise ValueError(f"Unknown task: {task}")

        res["wall_s"] = time.perf_counter() - t0
        summary["tasks"][task] = res
        results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== Finished label={args.label} in {time.perf_counter() - t_all:.1f}s -> {results_path} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

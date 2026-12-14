"""Pure-stdlib statistics, distribution-drift, and extraction/grading helpers for accuracy evals."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the 95% Wilson score interval (low, high) in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value for discordant pairs (b=P->F, c=F->P)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # Sum binomial probabilities in log-space to avoid overflow for large n.
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(m + 1):
        log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def paired_comparison(
    base_items: dict[str, dict[str, Any]],
    cand_items: dict[str, dict[str, Any]],
    *,
    pass_key: str = "passed",
) -> dict[str, Any]:
    """Compute paired accuracy, flip counts, exact McNemar p-value, and answer match rate."""
    shared = sorted(set(base_items) & set(cand_items))
    n = len(shared)
    both_pass = both_fail = regressions = improvements = 0
    regressed_ids: list[str] = []
    improved_ids: list[str] = []
    hash_total = hash_match = 0

    for tid in shared:
        b_item = base_items[tid]
        c_item = cand_items[tid]
        bp = bool(b_item.get(pass_key, False))
        cp = bool(c_item.get(pass_key, False))
        if bp and cp:
            both_pass += 1
        elif bp and not cp:
            regressions += 1
            regressed_ids.append(tid)
        elif not bp and cp:
            improvements += 1
            improved_ids.append(tid)
        else:
            both_fail += 1
        bh = b_item.get("answer_sha256")
        ch = c_item.get("answer_sha256")
        if bh is not None and ch is not None:
            hash_total += 1
            if bh == ch:
                hash_match += 1

    base_pass = both_pass + regressions
    cand_pass = both_pass + improvements
    base_rate = base_pass / n if n else 0.0
    cand_rate = cand_pass / n if n else 0.0
    return {
        "n": n,
        "base_pass": base_pass,
        "cand_pass": cand_pass,
        "base_rate": base_rate,
        "cand_rate": cand_rate,
        "delta_pp": 100.0 * (cand_rate - base_rate),
        "base_ci95": list(wilson_ci(base_pass, n)),
        "cand_ci95": list(wilson_ci(cand_pass, n)),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "regressions": regressions,
        "improvements": improvements,
        "flip_rate": (regressions + improvements) / n if n else 0.0,
        "mcnemar_p": mcnemar_exact(regressions, improvements),
        "exact_answer_match_rate": (hash_match / hash_total) if hash_total else None,
        "regressed_ids": regressed_ids,
        "improved_ids": improved_ids,
    }


def _complete_distribution(
    top_logprobs: dict[str, float],
    union_tokens: set[str],
    eps: float = 1e-12,
) -> dict[str, float]:
    """Turn a truncated top-K logprob map into a proper distribution over union_tokens + <OTHER>."""
    if not top_logprobs:
        uniform = 1.0 / (len(union_tokens) + 1)
        dist = {tok: uniform for tok in union_tokens}
        dist["<OTHER>"] = uniform
        return dist

    raw = {tok: min(1.0, max(eps, math.exp(lp))) for tok, lp in top_logprobs.items()}
    raw_sum = sum(raw.values())
    if raw_sum > 1.0:
        scale = (1.0 - eps) / raw_sum
        raw = {tok: p * scale for tok, p in raw.items()}
        raw_sum = sum(raw.values())

    residual = max(0.0, 1.0 - raw_sum)
    missing = union_tokens - raw.keys()
    min_known = min(raw.values())
    # Bound each unseen token by both the smallest observed top-K probability and a fair share of the tail.
    unseen_mass = min(min_known, residual / (len(missing) + 1)) if missing else 0.0
    unseen_mass = max(eps, unseen_mass) if missing else 0.0
    other_mass = max(eps, residual - len(missing) * unseen_mass)

    dist = {tok: raw.get(tok, unseen_mass) for tok in union_tokens}
    dist["<OTHER>"] = other_mass
    total = sum(dist.values())
    return {tok: p / total for tok, p in dist.items()}


def compare_token_distributions(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compare two top-K logprob distributions at a single token position."""
    if not ref_top or not cand_top:
        raise ValueError("Both ref_top and cand_top must be non-empty")

    union_tokens = set(ref_top) | set(cand_top)
    p = _complete_distribution(ref_top, union_tokens, eps=eps)
    q = _complete_distribution(cand_top, union_tokens, eps=eps)

    kl_fwd = 0.0
    kl_rev = 0.0
    jsd = 0.0
    for tok in p:
        pt = p[tok]
        qt = q[tok]
        mt = 0.5 * (pt + qt)
        kl_fwd += pt * math.log(pt / qt)
        kl_rev += qt * math.log(qt / pt)
        jsd += 0.5 * (pt * math.log(pt / mt) + qt * math.log(qt / mt))

    ref_ranked = sorted(ref_top.items(), key=lambda kv: (-kv[1], kv[0]))
    cand_ranked = sorted(cand_top.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_match = 1.0 if ref_ranked[0][0] == cand_ranked[0][0] else 0.0
    k5 = min(5, len(ref_ranked), len(cand_ranked))
    top5_ref = {tok for tok, _ in ref_ranked[:k5]}
    top5_cand = {tok for tok, _ in cand_ranked[:k5]}
    top5_overlap = len(top5_ref & top5_cand) / k5

    return {
        "kl_fwd": max(0.0, kl_fwd),
        "kl_rev": max(0.0, kl_rev),
        "jsd": max(0.0, jsd),
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def summarize_kl_probes(
    ref_probes: dict[str, dict[str, Any]],
    cand_probes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate KL divergence, JSD, top-k agreement, and PPL delta across shared probes."""
    shared = sorted(set(ref_probes) & set(cand_probes))
    kl_fwds: list[float] = []
    kl_revs: list[float] = []
    jsds: list[float] = []
    top1s: list[float] = []
    top5s: list[float] = []
    ref_nlls: list[float] = []
    cand_nlls: list[float] = []
    abs_lp_diffs: list[float] = []

    for pid in shared:
        r_positions = ref_probes[pid].get("positions") or []
        c_positions = cand_probes[pid].get("positions") or []
        if len(r_positions) != len(c_positions):
            raise ValueError(
                f"Probe {pid} length mismatch: ref={len(r_positions)} vs cand={len(c_positions)}"
            )
        for rp, cp in zip(r_positions, c_positions, strict=True):
            if rp.get("token") != cp.get("token"):
                raise ValueError(
                    f"Probe {pid} token mismatch: {rp.get('token')!r} vs {cp.get('token')!r}"
                )
            r_top = rp.get("top_logprobs")
            c_top = cp.get("top_logprobs")
            if r_top and c_top:
                m = compare_token_distributions(r_top, c_top)
                kl_fwds.append(m["kl_fwd"])
                kl_revs.append(m["kl_rev"])
                jsds.append(m["jsd"])
                top1s.append(m["top1_match"])
                top5s.append(m["top5_overlap"])
            r_lp = rp.get("token_logprob")
            c_lp = cp.get("token_logprob")
            if r_lp is not None and c_lp is not None:
                ref_nlls.append(-float(r_lp))
                cand_nlls.append(-float(c_lp))
                abs_lp_diffs.append(abs(float(r_lp) - float(c_lp)))

    ref_ppl = math.exp(statistics.fmean(ref_nlls)) if ref_nlls else None
    cand_ppl = math.exp(statistics.fmean(cand_nlls)) if cand_nlls else None
    delta_ppl = (cand_ppl - ref_ppl) if (ref_ppl is not None and cand_ppl is not None) else None
    rel_delta_ppl_pct = (
        (100.0 * delta_ppl / ref_ppl) if (delta_ppl is not None and ref_ppl) else None
    )

    return {
        "n_probes": len(shared),
        "n_positions": len(kl_fwds),
        "mean_kl_fwd": statistics.fmean(kl_fwds) if kl_fwds else None,
        "p95_kl_fwd": _percentile(kl_fwds, 0.95) if kl_fwds else None,
        "max_kl_fwd": max(kl_fwds) if kl_fwds else None,
        "mean_kl_rev": statistics.fmean(kl_revs) if kl_revs else None,
        "mean_jsd": statistics.fmean(jsds) if jsds else None,
        "p95_jsd": _percentile(jsds, 0.95) if jsds else None,
        "top1_agreement": statistics.fmean(top1s) if top1s else None,
        "top5_overlap": statistics.fmean(top5s) if top5s else None,
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "delta_ppl": delta_ppl,
        "rel_delta_ppl_pct": rel_delta_ppl_pct,
        "mean_abs_token_logprob_diff": statistics.fmean(abs_lp_diffs) if abs_lp_diffs else None,
        "max_abs_token_logprob_diff": max(abs_lp_diffs) if abs_lp_diffs else None,
    }


_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r"```(?:\w+)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    """Extract Python source from a chat response (prefers the last Python fenced block)."""
    stripped = text.strip()
    py_blocks = _FENCE_PY_RE.findall(stripped)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = _FENCE_ANY_RE.findall(stripped)
    if any_blocks:
        return any_blocks[-1].strip()
    return stripped


_ANSWER_TAG_RE = re.compile(r"\[ANSWER\](.*?)\[/ANSWER\]", re.DOTALL | re.IGNORECASE)
_ASSERT_OUT_RE = re.compile(r"assert\s+f\s*\(.*\)\s*==\s*(.+)", re.DOTALL)
_ASSERT_IN_RE = re.compile(r"assert\s+f\s*\((.*)\)\s*==\s*.+", re.DOTALL)


def extract_cruxeval_answer(text: str, mode: str) -> str:
    """Extract the predicted Python expression (mode='output' or 'input') from model text."""
    matches = _ANSWER_TAG_RE.findall(text)
    candidate = matches[-1].strip() if matches else text.strip()
    candidate = extract_python_code(candidate)
    # Strip inline backticks if the model wrapped a single expression in `...`.
    if len(candidate) >= 2 and candidate.startswith("`") and candidate.endswith("`") and "`" not in candidate[1:-1]:
        candidate = candidate[1:-1].strip()

    if mode == "output":
        m = _ASSERT_OUT_RE.search(candidate)
        if m:
            candidate = m.group(1).strip()
        elif "==" in candidate and candidate.lstrip().startswith("f("):
            candidate = candidate.split("==", 1)[1].strip()
    elif mode == "input":
        m = _ASSERT_IN_RE.search(candidate)
        if m:
            candidate = m.group(1).strip()
        elif candidate.startswith("f(") and candidate.endswith(")"):
            candidate = candidate[2:-1].strip()
    else:
        raise ValueError(f"Unknown CRUXEval mode: {mode}")

    return candidate.strip()


_CRUX_OUT_RUNNER = r"""
import json, sys

payload = json.loads(sys.stdin.read())
pred_expr = payload["pred_expr"]
gold_expr = payload["gold_expr"]

def strict_eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_eq(a[k], b[k]) for k in a)
    return a == b

try:
    gold = eval(gold_expr, {"__builtins__": __builtins__}, {})
    pred = eval(pred_expr, {"__builtins__": __builtins__}, {})
    ok = bool(strict_eq(pred, gold))
    print(json.dumps({"passed": ok, "reason": "ok" if ok else "mismatch"}))
except Exception as exc:
    print(json.dumps({"passed": False, "reason": f"{type(exc).__name__}: {exc}"}))
"""

_CRUX_IN_RUNNER = r"""
import json, sys

payload = json.loads(sys.stdin.read())
code = payload["code"]
pred_args = payload["pred_args"]
gold_expr = payload["gold_expr"]

def strict_eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_eq(a[k], b[k]) for k in a)
    return a == b

ns = {"__builtins__": __builtins__}
try:
    exec(code, ns, ns)
    gold = eval(gold_expr, {"__builtins__": __builtins__}, {})
    actual = eval(f"f({pred_args})", ns, ns)
    ok = bool(strict_eq(actual, gold))
    print(json.dumps({"passed": ok, "reason": "ok" if ok else "mismatch"}))
except Exception as exc:
    print(json.dumps({"passed": False, "reason": f"{type(exc).__name__}: {exc}"}))
"""


def _run_crux_subprocess(script: str, payload: dict[str, str], timeout_s: float) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (False, "timeout")
    if proc.returncode != 0:
        return (False, f"exit_{proc.returncode}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return (False, "empty_output")
    try:
        res = json.loads(lines[-1])
        return (bool(res.get("passed", False)), str(res.get("reason", "")))
    except json.JSONDecodeError:
        return (False, "invalid_json")


def grade_cruxeval_output(pred_expr: str, gold_output: str, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Grade a CRUXEval-O predicted output expression in an isolated subprocess."""
    if not pred_expr.strip():
        return (False, "empty_prediction")
    return _run_crux_subprocess(
        _CRUX_OUT_RUNNER, {"pred_expr": pred_expr, "gold_expr": gold_output}, timeout_s
    )


def grade_cruxeval_input(
    code: str, pred_args: str, gold_output: str, *, timeout_s: float = 3.0
) -> tuple[bool, str]:
    """Grade a CRUXEval-I predicted argument list by executing f(pred_args) == gold_output."""
    if not pred_args.strip():
        return (False, "empty_prediction")
    return _run_crux_subprocess(
        _CRUX_IN_RUNNER,
        {"code": code, "pred_args": pred_args, "gold_expr": gold_output},
        timeout_s,
    )

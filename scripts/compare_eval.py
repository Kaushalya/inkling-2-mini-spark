#!/usr/bin/env python3
"""Compare accuracy, paired flips, McNemar p-values, and KL drift across Inkling 2 Mini profiles.

Pure-stdlib script; works with system python3 or inside uv:
    python3 -m scripts.compare_eval --baseline eval_results/lossless \
        --candidates eval_results/tuned eval_results/mxfp8 eval_results/nvfp4
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from scripts.eval_metrics import paired_comparison, summarize_kl_probes, wilson_ci

METRIC_SPECS: list[tuple[str, str, str, bool]] = [
    # (display_name, task_key, pass_key, include_in_macro)
    ("HumanEval (base)", "humaneval", "base_passed", False),
    ("HumanEval+ (plus)", "humaneval", "plus_passed", True),
    ("MBPP (base)", "mbpp", "base_passed", False),
    ("MBPP+ (plus)", "mbpp", "plus_passed", True),
    ("CRUXEval-O", "cruxeval_o", "passed", True),
    ("CRUXEval-I", "cruxeval_i", "passed", True),
    ("IFEval Prompt (strict)", "ifeval", "strict_passed", True),
    ("IFEval Prompt (loose)", "ifeval", "loose_passed", False),
]


def _load_run(run_dir: Path) -> dict[str, Any]:
    results_path = run_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    data["_dir"] = str(run_dir)
    kl_path = run_dir / "kl_probes.json.gz"
    if kl_path.exists():
        with gzip.open(kl_path, "rt", encoding="utf-8") as fh:
            data["_kl"] = json.load(fh)["probes"]
    else:
        data["_kl"] = None
    return data


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * val:.2f}%"


def _fmt_delta(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f} pp"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def build_comparison(baseline: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    base_label = baseline["label"]
    base_tasks = baseline.get("tasks") or {}

    accuracy_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for display_name, task_key, pass_key, in_macro in METRIC_SPECS:
        if task_key not in base_tasks:
            continue
        base_items = base_tasks[task_key].get("items") or {}
        if not base_items:
            continue
        n = len(base_items)
        base_pass = sum(1 for v in base_items.values() if v.get(pass_key))
        base_rate = base_pass / n
        base_ci = list(wilson_ci(base_pass, n))

        row: dict[str, Any] = {
            "metric": display_name,
            "task": task_key,
            "pass_key": pass_key,
            "in_macro": in_macro,
            "n": n,
            "baseline": {
                "label": base_label,
                "pass": base_pass,
                "rate": base_rate,
                "ci95": base_ci,
            },
            "candidates": {},
        }

        for cand in candidates:
            clabel = cand["label"]
            ctask = (cand.get("tasks") or {}).get(task_key)
            if not ctask or not ctask.get("items"):
                continue
            comp = paired_comparison(base_items, ctask["items"], pass_key=pass_key)
            row["candidates"][clabel] = {
                "n": comp["n"],
                "pass": comp["cand_pass"],
                "rate": comp["cand_rate"],
                "ci95": comp["cand_ci95"],
                "delta_pp": comp["delta_pp"],
            }
            paired_rows.append({"metric": display_name, "candidate": clabel, **comp})

        accuracy_rows.append(row)

    # Also record IFEval instruction-level metrics if present.
    ifeval_inst: dict[str, dict[str, Any]] = {}
    for run in [baseline, *candidates]:
        itask = (run.get("tasks") or {}).get("ifeval")
        if itask and "inst_strict_rate" in itask:
            ifeval_inst[run["label"]] = {
                "inst_strict_pass": itask["inst_strict_pass"],
                "inst_strict_total": itask["inst_strict_total"],
                "inst_strict_rate": itask["inst_strict_rate"],
                "inst_loose_pass": itask["inst_loose_pass"],
                "inst_loose_total": itask["inst_loose_total"],
                "inst_loose_rate": itask["inst_loose_rate"],
            }

    # Macro average over primary metrics present in all runs.
    macro: dict[str, float] = {}
    primary_rows = [r for r in accuracy_rows if r["in_macro"]]
    if primary_rows:
        macro[base_label] = statistics.fmean(r["baseline"]["rate"] for r in primary_rows)
        for cand in candidates:
            clabel = cand["label"]
            rates = [r["candidates"][clabel]["rate"] for r in primary_rows if clabel in r["candidates"]]
            if len(rates) == len(primary_rows):
                macro[clabel] = statistics.fmean(rates)

    # KL / distribution drift summary.
    kl_comparisons: dict[str, dict[str, Any]] = {}
    if baseline.get("_kl"):
        for cand in candidates:
            if cand.get("_kl"):
                kl_comparisons[cand["label"]] = summarize_kl_probes(baseline["_kl"], cand["_kl"])

    # Token and runtime stats per profile.
    runtime_stats: dict[str, dict[str, Any]] = {}
    for run in [baseline, *candidates]:
        tasks = run.get("tasks") or {}
        total_toks = 0
        total_wall = 0.0
        total_items = 0
        total_trunc = 0
        per_task: dict[str, Any] = {}
        for tkey, tval in tasks.items():
            if tkey == "kl":
                continue
            ts = tval.get("token_stats") or {}
            wall = float(tval.get("wall_s") or 0.0)
            toks = int(ts.get("total_completion_tokens") or 0)
            n_items = int(tval.get("n") or 0)
            trunc = int(ts.get("truncated_count") or 0)
            total_toks += toks
            total_wall += wall
            total_items += n_items
            total_trunc += trunc
            per_task[tkey] = {
                "mean_tokens": ts.get("mean_completion_tokens"),
                "truncated_count": trunc,
                "wall_s": wall,
            }
        runtime_stats[run["label"]] = {
            "total_items": total_items,
            "total_completion_tokens": total_toks,
            "mean_completion_tokens": (total_toks / total_items) if total_items else None,
            "truncated_count": total_trunc,
            "truncated_rate": (total_trunc / total_items) if total_items else None,
            "total_wall_s": total_wall,
            "agg_tok_s": (total_toks / total_wall) if total_wall > 0 else None,
            "per_task": per_task,
        }

    return {
        "baseline": base_label,
        "candidates": [c["label"] for c in candidates],
        "model": baseline.get("model"),
        "settings": baseline.get("settings"),
        "accuracy": accuracy_rows,
        "ifeval_instruction_level": ifeval_inst,
        "macro_primary": macro,
        "paired": paired_rows,
        "kl": kl_comparisons,
        "runtime": runtime_stats,
    }


def render_markdown(comp: dict[str, Any]) -> str:
    base = comp["baseline"]
    cands = comp["candidates"]
    lines: list[str] = []

    lines.append(f"# Accuracy & Distribution-Drift Comparison (Baseline: `{base}`)")
    lines.append("")
    if comp.get("model"):
        settings = comp.get("settings") or {}
        lines.append(
            f"Model: `{comp['model']}` · `temperature={settings.get('temperature')}` · "
            f"`reasoning_effort={settings.get('reasoning_effort')}` · "
            f"`thinking_budget={settings.get('thinking_budget')}` · "
            f"`max_tokens={settings.get('max_tokens')}`"
        )
        lines.append("")

    # Table 1: Accuracy
    lines.append("## 1. Benchmark Accuracy vs. Baseline")
    lines.append("")
    header = ["Benchmark", "N", f"`{base}` (95% CI)"]
    align = ["---", "---:", "---:"]
    for c in cands:
        header.extend([f"`{c}`", f"Δ `{c}`"])
        align.extend(["---:", "---:"])
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(align) + " |")

    for row in comp["accuracy"]:
        b = row["baseline"]
        ci_lo, ci_hi = b["ci95"]
        cells = [
            row["metric"],
            str(row["n"]),
            f"{100 * b['rate']:.2f}% ({b['pass']}/{row['n']}, [{100 * ci_lo:.1f}, {100 * ci_hi:.1f}])",
        ]
        for c in cands:
            cd = row["candidates"].get(c)
            if cd:
                cells.append(f"{100 * cd['rate']:.2f}% ({cd['pass']}/{cd['n']})")
                cells.append(_fmt_delta(cd["delta_pp"]))
            else:
                cells.extend(["—", "—"])
        lines.append("| " + " | ".join(cells) + " |")

    # IFEval instruction-level row
    inst = comp.get("ifeval_instruction_level") or {}
    if base in inst:
        bi = inst[base]
        cells = [
            "IFEval Inst (strict)",
            str(bi["inst_strict_total"]),
            f"{100 * bi['inst_strict_rate']:.2f}% ({bi['inst_strict_pass']}/{bi['inst_strict_total']})",
        ]
        for c in cands:
            ci = inst.get(c)
            if ci:
                cells.append(
                    f"{100 * ci['inst_strict_rate']:.2f}% ({ci['inst_strict_pass']}/{ci['inst_strict_total']})"
                )
                cells.append(_fmt_delta(100.0 * (ci["inst_strict_rate"] - bi["inst_strict_rate"])))
            else:
                cells.extend(["—", "—"])
        lines.append("| " + " | ".join(cells) + " |")

    macro = comp.get("macro_primary") or {}
    if base in macro:
        cells = ["**Macro Avg (5 primary)**", "—", f"**{100 * macro[base]:.2f}%**"]
        for c in cands:
            if c in macro:
                cells.append(f"**{100 * macro[c]:.2f}%**")
                cells.append(f"**{_fmt_delta(100.0 * (macro[c] - macro[base]))}**")
            else:
                cells.extend(["—", "—"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Table 2: Paired flips & McNemar significance
    lines.append("## 2. Paired Flips & Exact McNemar Significance")
    lines.append("")
    lines.append(
        "| Benchmark | Profile | Both Pass | Both Fail | Regress (P→F) | Improve (F→P) | Flip % | McNemar p | Exact Match % |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in comp["paired"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["metric"],
                    f"`{row['candidate']}`",
                    str(row["both_pass"]),
                    str(row["both_fail"]),
                    str(row["regressions"]),
                    str(row["improvements"]),
                    _fmt_pct(row["flip_rate"]),
                    _fmt_p(row["mcnemar_p"]),
                    _fmt_pct(row["exact_answer_match_rate"]),
                ]
            )
            + " |"
        )
    lines.append("")

    # Table 3: Distribution Drift (KL / JSD / Top-1 / PPL)
    kl = comp.get("kl") or {}
    if kl:
        lines.append("## 3. Teacher-Forced Distribution Drift vs. Baseline (KL / JSD / Top-k / PPL)")
        lines.append("")
        lines.append(
            "| Profile | Positions | Mean KL(base‖cand) | p95 KL | Mean JSD | Top-1 Agree | Top-5 Overlap | Base PPL | Cand PPL | ΔPPL % | Mean \\|Δlogp\\| |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in cands:
            m = kl.get(c)
            if not m:
                continue
            rel = m.get("rel_delta_ppl_pct")
            rel_str = "—" if rel is None else f"{'+' if rel > 0 else ''}{rel:.3f}%"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{c}`",
                        str(m["n_positions"]),
                        _fmt_num(m["mean_kl_fwd"], 5),
                        _fmt_num(m["p95_kl_fwd"], 5),
                        _fmt_num(m["mean_jsd"], 5),
                        _fmt_pct(m["top1_agreement"]),
                        _fmt_pct(m["top5_overlap"]),
                        _fmt_num(m["ref_ppl"], 4),
                        _fmt_num(m["cand_ppl"], 4),
                        rel_str,
                        _fmt_num(m["mean_abs_token_logprob_diff"], 5),
                    ]
                )
                + " |"
            )
        lines.append("")

    # Table 4: Runtime / Tokens / Truncation
    runtime = comp.get("runtime") or {}
    if runtime:
        lines.append("## 4. Output Length, Truncation & Eval Throughput")
        lines.append("")
        lines.append(
            "| Profile | Tasks | Mean Output Tok | Total Output Tok | Truncated | Total Wall (s) | Agg Eval tok/s |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label in [base, *cands]:
            rt = runtime.get(label)
            if not rt:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{label}`",
                        str(rt["total_items"]),
                        _fmt_num(rt["mean_completion_tokens"], 1),
                        str(rt["total_completion_tokens"]),
                        f"{rt['truncated_count']} ({_fmt_pct(rt['truncated_rate'])})",
                        _fmt_num(rt["total_wall_s"], 1),
                        _fmt_num(rt["agg_tok_s"], 1),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline profile output directory")
    parser.add_argument(
        "--candidates", required=True, nargs="+", type=Path, help="Candidate profile output directories"
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    baseline = _load_run(args.baseline)
    candidates = [_load_run(p) for p in args.candidates]
    comp = build_comparison(baseline, candidates)
    md = render_markdown(comp)
    print(md)

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

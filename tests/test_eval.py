"""Pure-stdlib unit tests for scripts.eval_metrics and scripts.compare_eval."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.compare_eval import build_comparison, render_markdown
from scripts.eval_metrics import (
    compare_token_distributions,
    extract_cruxeval_answer,
    extract_python_code,
    grade_cruxeval_input,
    grade_cruxeval_output,
    mcnemar_exact,
    paired_comparison,
    summarize_kl_probes,
    wilson_ci,
)


class TestEvalMetrics(unittest.TestCase):
    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(80, 100)
        self.assertGreater(lo, 0.70)
        self.assertLess(lo, 0.80)
        self.assertGreater(hi, 0.80)
        self.assertLess(hi, 0.88)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))
        lo0, hi0 = wilson_ci(0, 50)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(5, 5), 1.0)
        # b=10, c=0 => 2 * (0.5 ** 10) = 2 / 1024
        self.assertAlmostEqual(mcnemar_exact(10, 0), 2.0 / 1024.0, places=10)
        self.assertAlmostEqual(mcnemar_exact(0, 10), 2.0 / 1024.0, places=10)
        # Symmetric and bounded in [0, 1]
        self.assertAlmostEqual(mcnemar_exact(12, 3), mcnemar_exact(3, 12), places=12)

    def test_paired_comparison(self):
        base = {
            "t1": {"passed": True, "answer_sha256": "aaa"},
            "t2": {"passed": True, "answer_sha256": "bbb"},
            "t3": {"passed": False, "answer_sha256": "ccc"},
            "t4": {"passed": False, "answer_sha256": "ddd"},
        }
        cand = {
            "t1": {"passed": True, "answer_sha256": "aaa"},
            "t2": {"passed": False, "answer_sha256": "xxx"},
            "t3": {"passed": True, "answer_sha256": "yyy"},
            "t4": {"passed": False, "answer_sha256": "ddd"},
        }
        res = paired_comparison(base, cand)
        self.assertEqual(res["n"], 4)
        self.assertEqual(res["both_pass"], 1)
        self.assertEqual(res["both_fail"], 1)
        self.assertEqual(res["regressions"], 1)
        self.assertEqual(res["improvements"], 1)
        self.assertAlmostEqual(res["delta_pp"], 0.0)
        self.assertAlmostEqual(res["flip_rate"], 0.5)
        self.assertAlmostEqual(res["exact_answer_match_rate"], 0.5)
        self.assertEqual(res["regressed_ids"], ["t2"])
        self.assertEqual(res["improved_ids"], ["t3"])

    def test_token_distribution_identical_and_shifted(self):
        ref = {"a": math.log(0.7), "b": math.log(0.2), "c": math.log(0.05)}
        same = compare_token_distributions(ref, ref)
        self.assertAlmostEqual(same["kl_fwd"], 0.0, places=10)
        self.assertAlmostEqual(same["kl_rev"], 0.0, places=10)
        self.assertAlmostEqual(same["jsd"], 0.0, places=10)
        self.assertEqual(same["top1_match"], 1.0)
        self.assertEqual(same["top5_overlap"], 1.0)

        shifted = {"b": math.log(0.6), "a": math.log(0.3), "d": math.log(0.05)}
        diff = compare_token_distributions(ref, shifted)
        self.assertGreater(diff["kl_fwd"], 0.1)
        self.assertGreater(diff["jsd"], 0.02)
        self.assertLessEqual(diff["jsd"], math.log(2.0) + 1e-9)
        self.assertEqual(diff["top1_match"], 0.0)
        self.assertAlmostEqual(diff["top5_overlap"], 2.0 / 3.0)

    def test_summarize_kl_probes(self):
        ref_probes = {
            "p1": {
                "positions": [
                    {"token": "def", "token_logprob": math.log(0.8), "top_logprobs": {"def": math.log(0.8), "class": math.log(0.1)}},
                    {"token": " f", "token_logprob": math.log(0.5), "top_logprobs": {" f": math.log(0.5), " g": math.log(0.4)}},
                ]
            }
        }
        cand_probes = {
            "p1": {
                "positions": [
                    {"token": "def", "token_logprob": math.log(0.75), "top_logprobs": {"def": math.log(0.75), "class": math.log(0.15)}},
                    {"token": " f", "token_logprob": math.log(0.45), "top_logprobs": {" f": math.log(0.45), " g": math.log(0.45)}},
                ]
            }
        }
        s = summarize_kl_probes(ref_probes, cand_probes)
        self.assertEqual(s["n_probes"], 1)
        self.assertEqual(s["n_positions"], 2)
        self.assertGreater(s["mean_kl_fwd"], 0.0)
        self.assertGreater(s["cand_ppl"], s["ref_ppl"])
        self.assertEqual(s["top1_agreement"], 1.0)

    def test_extract_python_code(self):
        raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertEqual(extract_python_code(raw), "def add(a, b):\n    return a + b")
        multi = "```python\nx = 1\n```\nBetter:\n```python\ndef f(): return 2\n```"
        self.assertEqual(extract_python_code(multi), "def f(): return 2")

    def test_cruxeval_extraction_and_grading(self):
        out_text = "[ANSWER]\nassert f('hi') == 'hia'\n[/ANSWER]"
        self.assertEqual(extract_cruxeval_answer(out_text, "output"), "'hia'")
        ok, _ = grade_cruxeval_output("'hia'", "'hia'")
        self.assertTrue(ok)
        # Ensure bool vs int is strictly distinguished (True != 1 in CRUXEval)
        ok_bool, _ = grade_cruxeval_output("1", "True")
        self.assertFalse(ok_bool)

        in_text = "[ANSWER]\nassert f('ba', 'nana') == 'banana'\n[/ANSWER]"
        self.assertEqual(extract_cruxeval_answer(in_text, "input"), "'ba', 'nana'")
        ok_in, _ = grade_cruxeval_input("def f(a, b):\n    return a + b\n", "'ba', 'nana'", "'banana'")
        self.assertTrue(ok_in)
        ok_in_alt, _ = grade_cruxeval_input("def f(a, b):\n    return a + b\n", "'ban', 'ana'", "'banana'")
        self.assertTrue(ok_in_alt)
        ok_in_bad, _ = grade_cruxeval_input("def f(a, b):\n    return a + b\n", "'foo', 'bar'", "'banana'")
        self.assertFalse(ok_in_bad)

    def test_compare_eval_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, he_pass, lp in [("lossless", True, math.log(0.9)), ("nvfp4", False, math.log(0.8))]:
                d = root / label
                d.mkdir()
                (d / "results.json").write_text(
                    json.dumps(
                        {
                            "label": label,
                            "model": "thinkingmachines/Inkling-2-Mini",
                            "settings": {"temperature": 0.0, "reasoning_effort": "none", "max_tokens": 2048},
                            "tasks": {
                                "humaneval": {
                                    "n": 2,
                                    "wall_s": 5.0,
                                    "token_stats": {
                                        "total_completion_tokens": 200,
                                        "mean_completion_tokens": 100.0,
                                        "truncated_count": 0,
                                    },
                                    "items": {
                                        "HumanEval/0": {
                                            "passed": True,
                                            "base_passed": True,
                                            "plus_passed": True,
                                            "answer_sha256": "same",
                                        },
                                        "HumanEval/1": {
                                            "passed": he_pass,
                                            "base_passed": he_pass,
                                            "plus_passed": he_pass,
                                            "answer_sha256": label,
                                        },
                                    },
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                with gzip.open(d / "kl_probes.json.gz", "wt", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "probes": {
                                "p1": {
                                    "positions": [
                                        {
                                            "token": "x",
                                            "token_logprob": lp,
                                            "top_logprobs": {"x": lp, "y": math.log(1.0 - math.exp(lp))},
                                        }
                                    ]
                                }
                            }
                        },
                        fh,
                    )

            from scripts.compare_eval import _load_run

            base = _load_run(root / "lossless")
            cand = _load_run(root / "nvfp4")
            comp = build_comparison(base, [cand])
            md = render_markdown(comp)
            self.assertIn("HumanEval+ (plus)", md)
            self.assertIn("nvfp4", md)
            self.assertIn("-50.00 pp", md)
            self.assertIn("Teacher-Forced Distribution Drift", md)
            # Every Markdown table row must have consistent unescaped pipe counts.
            table_lines = [line for line in md.splitlines() if line.startswith("|")]
            self.assertTrue(table_lines)
            for idx, line in enumerate(table_lines):
                if line.startswith("| ---"):
                    hdr_cols = len(table_lines[idx - 1].replace("\\|", "").split("|"))
                    sep_cols = len(line.replace("\\|", "").split("|"))
                    self.assertEqual(hdr_cols, sep_cols, f"Table header/sep mismatch: {table_lines[idx - 1]}")


if __name__ == "__main__":
    unittest.main()

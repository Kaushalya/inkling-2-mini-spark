import unittest
from unittest.mock import patch

from scripts import bench_generation as gen


def mark(count, elapsed, drafts, accepted):
    return {
        "count": count,
        "elapsed": elapsed,
        "answer_chars": count,
        "reasoning_chars": 0,
        "metrics": {
            "drafts": drafts,
            "draft": 2 * drafts,
            "accepted": accepted,
            "pos_0": min(accepted, drafts),
            "pos_1": max(0, accepted - drafts),
        },
    }


class TestGeneration(unittest.TestCase):
    def test_window(self):
        start = mark(1, 0, 0, 0)
        end = mark(17, 0.4, 10, 6)
        row = gen.window_summary(start, end, False)
        self.assertEqual(row["tokens_per_step"], 1.6)
        self.assertEqual(row["step_ms"], 40)
        self.assertEqual(row["acceptance_pct"], 30)
        self.assertEqual(row["tok_s"], 40)
        self.assertEqual(row["answer_chars"], 16)

    def test_ignore_counter_skew_and_missing_metrics(self):
        start = mark(1, 0, 0, 0)
        end = mark(17, 0.4, 10, 7)
        self.assertIsNone(gen.window_summary(start, end, False)["steps"])
        self.assertEqual(gen.window_summary(start, end, True)["steps"], 10)
        self.assertIsNone(gen.window_summary(start, mark(17, 0.4, 10, 9), True)["steps"])
        end["metrics"] = None
        row = gen.window_summary(start, end, True)
        self.assertIsNone(row["tokens_per_step"])
        self.assertEqual(row["tok_s"], 40)

    def test_short_final_window_and_natural_stop(self):
        def stream(*args, on_tokens, **kwargs):
            self.assertFalse(kwargs["ignore_eos"])
            on_tokens(1, 0, "a", "")
            on_tokens(17, 0.4, "b", "")
            on_tokens(19, 0.44, "c", "")
            return {
                "text": "pass",
                "finish_reason": "stop",
                "first_count": 1,
                "repeated": False,
                "ttft_s": 0.1,
            }

        marks = [mark(1, 0, 0, 0), mark(17, 0.4, 10, 6), mark(19, 0.44, 11, 7)]
        with (
            patch.object(gen, "stream_chat", side_effect=stream),
            patch.object(gen, "fetch_spec_metrics", side_effect=[m["metrics"] for m in marks]),
        ):
            r = gen.measure("http://example.invalid/v1", "test", "python_ttl_lru", 4096, 16)
        self.assertTrue(r["parse_ok"])
        self.assertEqual(r["first_answer_s"], 0.1)
        self.assertTrue(r["complete"])
        self.assertEqual([w["end"] for w in r["windows"]], [17, 19])
        self.assertEqual(r["overall"]["steps"], 11)
        self.assertNotIn("text", r)

    def test_truncation_with_and_without_answer(self):
        for text in ("", "def f("):

            def stream(*args, on_tokens, text=text, **kwargs):
                self.assertEqual(kwargs["thinking_budget"], 8)
                on_tokens(1, 0, "", "a")
                on_tokens(16, 0.4, text, "b")
                return {
                    "text": text,
                    "finish_reason": "length",
                    "first_count": 1,
                    "repeated": False,
                    "ttft_s": 0.1,
                }

            with (
                patch.object(gen, "stream_chat", side_effect=stream),
                patch.object(gen, "fetch_spec_metrics", return_value=None),
            ):
                r = gen.measure("http://example.invalid/v1", "test", "python_ttl_lru", 16, 16, 8)
            self.assertFalse(r["complete"])
            self.assertEqual(r["valid"], bool(text))
            self.assertEqual(r["first_answer_s"], 0.5 if text else None)
            self.assertEqual(r["first_answer_count"], 16 if text else None)
            self.assertNotIn("parse_ok", r)

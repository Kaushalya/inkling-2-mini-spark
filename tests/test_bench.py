import io
import json
import tempfile
import threading
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from scripts import bench_5x as bench


def event(count, answer="", reason="", finish=None):
    choice = {
        "delta": {"content": answer, "reasoning": reason},
        "token_ids": [count],
        "finish_reason": finish,
    }
    data = {"choices": [choice], "usage": {"prompt_tokens": 17, "completion_tokens": count}}
    return "data: " + json.dumps(data) + "\n\n"


DONE = "data: [DONE]\n\n"


class TestBench(unittest.TestCase):
    def stream(self, body, limit):
        with patch.object(bench, "urlopen", return_value=io.BytesIO(body.encode())):
            return bench.stream_chat(
                "http://example.invalid/v1", "test", [], max_tokens=limit, temperature=0
            )

    def test_optional_thinking_budget(self):
        data = event(1, reason="x") + event(2, "a", finish="length") + DONE
        for budget in (None, 0, 1, -1, 2, 3):
            with (
                self.subTest(budget=budget),
                patch.object(bench, "urlopen", return_value=io.BytesIO(data.encode())) as send,
            ):

                def run(budget=budget):
                    return bench.stream_chat(
                        "http://example.invalid/v1",
                        "test",
                        [],
                        max_tokens=2,
                        temperature=0,
                        thinking_budget=budget,
                    )

                if budget is not None and not 0 <= budget < 2:
                    with self.assertRaises(ValueError):
                        run()
                    send.assert_not_called()
                    continue
                run()
                payload = json.loads(send.call_args.args[0].data)
                if budget is None:
                    self.assertNotIn("thinking_token_budget", payload)
                else:
                    self.assertEqual(payload["thinking_token_budget"], budget)

    def test_counts_at_event_boundaries(self):
        data = event(3, reason="secret") + event(7, "answer", finish="length") + DONE
        with patch.object(bench.time, "perf_counter", side_effect=[1, 2, 4, 5]):
            out = self.stream(data, 7)
        self.assertEqual(out["text"], "answer")
        self.assertEqual(out["answer_chars"], 6)
        self.assertEqual(out["reasoning_chars"], 6)
        self.assertEqual(out["decode_tps"], 2)
        self.assertEqual(out["ttft_s"], 1)
        self.assertIsNone(out["token_sha256"])

    def test_reject_invalid_streams(self):
        complete = event(1, "a") + event(2, "b", finish="length")
        for body in [
            complete,
            event(2, "ab", finish="length") + DONE,
            event(2, "a") + event(1, "b") + event(2, "c", finish="length") + DONE,
            event(1) + event(2, finish="length") + DONE,
            event(1, "a", finish="length") + DONE,
        ]:
            with self.assertRaises(ValueError):
                self.stream(body, 2)
        self.assertTrue(self.stream(complete + DONE, 2)["token_sha256"])

    def test_metrics_require_complete_single_series(self):
        metrics = "\n".join(name + '{engine="0"} 0' for name in bench.SPEC_COUNTERS.values())
        pos = '\nvllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 0'
        self.assertIsNone(bench.parse_spec_metrics(pos))
        self.assertIsNone(bench.parse_spec_metrics(metrics + pos + pos))
        self.assertIsNone(bench.parse_spec_metrics(metrics.replace('engine="0"', 'engine="1"', 1)))
        start = bench.parse_spec_metrics(metrics + pos)
        end = dict(start, drafts=3, draft=21, accepted=2, pos_0=2)
        self.assertEqual(bench.spec_delta(start, end)["pos_0"], 2)
        self.assertIsNone(bench.spec_delta(start, dict(end, accepted=3)))
        self.assertIsNone(bench.spec_delta(end, start))
        self.assertIsNone(bench.spec_delta(None, end))
        self.assertIsNone(bench.spec_delta(end, end))

    def test_step_uses_total_time_and_matched_drafts(self):
        outputs = [
            {
                "decode_s": 4 / rate,
                "decode_tps": rate,
                "completion_tokens": 5,
                "first_count": 1,
                "repeated": False,
                "ttft_s": 0.1,
            }
            for rate in [50, 100]
        ]
        before = {"drafts": 0, "accepted": 0, "draft": 0}
        after = {"drafts": 3, "accepted": 5, "draft": 21}
        self.assertEqual(bench.summarize_round(outputs, before, after)["step_ms"], 40)
        outputs[0]["needles_found"] = 2
        self.assertFalse(bench.summarize_round(outputs, before, after)["valid"])
        self.assertIsNone(bench.summarize_round(outputs, None, None)["step_ms"])
        self.assertIsNone(bench.summarize_round(outputs, before, dict(after, drafts=4))["step_ms"])

    def test_stats(self):
        self.assertIsNone(bench.summarize([])["mean"])
        self.assertIsNone(bench.summarize([1])["ci95"])
        self.assertAlmostEqual(bench.summarize([1, 2, 3, 4, 5])["ci95"], 1.96324, places=4)
        self.assertIsNone(bench.summarize(list(range(32)))["ci95"])

    def test_final_block_and_hash_checks(self):
        request = {
            "decode_s": 0.2,
            "decode_tps": 30.0,
            "completion_tokens": 7,
            "first_count": 1,
            "repeated": False,
            "ttft_s": 0.1,
        }
        after = {"drafts": 4, "accepted": 3, "draft": 8, "pos_0": 2, "pos_1": 1}
        row = bench.summarize_round([request], dict.fromkeys(after, 0), after)
        self.assertEqual(row["step_ms"], 50)
        self.assertEqual(row["counter_excess_tokens"], 1)
        self.assertEqual(row["per_position_pct"], [50, 25])

        def config(token):
            entries = [
                {"task": task, "prompt_sha256": task, "token_sha256": token}
                for task, _ in bench.CODE_TASKS
            ]
            return {"coding": {"tps": {"rounds": [{"requests": entries}]}}}

        ref = config("a")
        self.assertTrue(all(bench.compare_coding(ref, config("a")).values()))
        self.assertFalse(any(bench.compare_coding(ref, config("b")).values()))
        self.assertFalse(any(bench.compare_coding(config(None), config(None)).values()))

    def test_size_before_timing(self):
        def count(req, **kwargs):
            payload = json.loads(req.data)
            self.assertEqual(req.full_url, "http://example.invalid/tokenize")
            self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "none"})
            doc = payload["messages"][0]["content"]
            n = doc.count("[Block ") * 44 + 38 + doc.count(" x")
            return io.BytesIO(json.dumps({"count": n}).encode())

        with patch.object(bench, "urlopen", side_effect=count):
            prompt = bench.sized_prompt("http://example.invalid/v1", "test", 40960, "test123")
        self.assertEqual(prompt.count("test123"), 1)
        self.assertEqual(prompt.count("[Block ") * 44 + 38 + prompt.count(" x"), 40960)

    def test_preserve_prior_rounds_on_failure(self):
        row = {"tps": 12, "valid": True, "requests": [{}]}
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(
                out=str(Path(directory) / "runs.json"),
                compare=None,
                runs=2,
                label="trial",
                prefill_tokens=32768,
                base_url="http://example.invalid/v1",
                workloads=["prefill"],
                no_warmup=True,
            )
            with (
                patch.object(bench, "get_json", return_value={"data": [{"id": "test"}]}),
                patch.object(bench, "measure_round", side_effect=[row, ValueError("bad stream")]),
                patch("builtins.print"),
            ):
                bench.run_benchmark(args)
            cfg = json.loads(Path(args.out).read_text())["configs"][0]
            self.assertFalse(cfg["valid"])
            self.assertEqual(cfg["errors"], [{"error": "ValueError", "round": 2, "workload": "prefill"}])
            self.assertEqual(cfg["prefill_32k"]["samples"], [12])
            self.assertNotIn("base_url", cfg["settings"])

    def test_overlap_and_separate_cache_delta(self):
        args = Namespace(tokens=256, prefill_tokens=32768, seed=42)
        prefill_launched = threading.Event()

        def fake(*args, first_event, max_tokens, **kwargs):
            if first_event:
                first_event.set()
                self.assertTrue(prefill_launched.wait(timeout=2))
            else:
                prefill_launched.set()
            return {
                "prompt_tokens": 64 if first_event else 32768,
                "completion_tokens": max_tokens,
                "text": "ok",
                "cached_tokens": None,
                "ttft_s": 0.1 if first_event else 10,
                "decode_tps": 24 if first_event else 80,
                "repeated": False,
            }

        with (
            patch.object(bench, "stream_chat", side_effect=fake),
            patch.object(bench, "sized_prompt", return_value="test"),
            patch.object(
                bench, "fetch_spec_metrics", side_effect=[{"cached": 0}, {"cached": 64}, {"cached": 64}]
            ),
        ):
            row = bench.measure_round(args, "http://example.invalid/v1", "test", "mixed", 0)
        self.assertEqual(row["tps"], 24)
        self.assertEqual(row["ttft_ms"], 10000)
        self.assertEqual(row["requests"][1]["cached_tokens"], 0)
        self.assertNotIn("step_ms", row)

    def test_long_scores_only_finished_answers_by_default(self):
        args = Namespace(seed=42, long_tokens=40960, long_output_tokens=1024, fixed_long=False)
        result = {
            "prompt_tokens": 40960,
            "completion_tokens": 1024,
            "decode_tps": 44,
            "ttft_s": 12,
            "cached_tokens": None,
            "repeated": False,
            "text": "9E3ADA028D EF985D830D 591B5C3F5A",
            "finish_reason": "length",
        }
        with (
            patch.object(bench, "stream_chat", side_effect=lambda *a, **kw: result.copy()) as stream,
            patch.object(bench, "sized_prompt", return_value="test"),
            patch.object(bench, "fetch_spec_metrics", return_value=None),
        ):

            def measure():
                return bench.measure_round(args, "http://example.invalid/v1", "test", "long", 0)

            self.assertFalse(measure()["valid"])
            self.assertFalse(stream.call_args.kwargs["ignore_eos"])
            self.assertEqual(stream.call_args.kwargs["max_tokens"], 1024)
            args.fixed_long = True
            self.assertTrue(measure()["valid"])
            self.assertTrue(stream.call_args.kwargs["ignore_eos"])
            args.fixed_long = False
            result.update(finish_reason="stop", completion_tokens=480)
            self.assertTrue(measure()["valid"])
            result.update(text="")
            self.assertFalse(measure()["valid"])

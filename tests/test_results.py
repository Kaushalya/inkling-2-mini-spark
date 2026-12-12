import gzip
import itertools
import json
import unittest
from pathlib import Path

from scripts.bench_5x import compare_coding
from scripts.bench_generation import window_summary
from scripts.summarize_profile import summarize, union_us
from scripts.summarize_runs import rows


class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "docs/results/2026-12-12-gb10.json.gz"
        with gzip.open(path, "rt") as archive:
            cls.data = json.load(archive)
        cls.configs = {c["label"]: c for c in cls.data["configs"]}

    def test_archive_links_and_hashes(self):
        servers = {s["label"] for s in self.data["servers"]}
        self.assertEqual(len(self.configs), len(self.data["configs"]))
        for config in self.configs.values():
            self.assertIn(config["server"], servers)
        self.assertTrue(all(compare_coding(self.configs["ref"], self.configs["strict"]).values()))
        self.assertEqual(sum(compare_coding(self.configs["k7a"], self.configs["k3"]).values()), 3)

    def test_table_uses_valid_rounds(self):
        table = {(r[0], r[1]): r for r in rows(self.data)}
        self.assertEqual(table["k7a-legacy", "decode_41k"][3:6], ["0/2", "—", "—"])
        self.assertEqual(table["k7a", "c8"][3:5], ["6/6", "276.54"])
        self.assertEqual(table["k7a", "c8"][7], "2.67")


class TestLongResults(unittest.TestCase):
    directory = Path(__file__).resolve().parents[1] / "docs/results"

    @classmethod
    def setUpClass(cls):
        with gzip.open(cls.directory / "2026-12-12-long-generation.json.gz", "rt") as archive:
            cls.data = json.load(archive)

    def test_profile_overlap(self):
        self.assertEqual(union_us([(2, 5), (1, 3), (1, 2), (8, 9)]), 5)
        with gzip.open(self.directory / "2026-12-12-nvfp4-kernels.json.gz", "rt") as trace:
            self.assertEqual(summarize(json.load(trace)), self.data["trace"])

    def test_matched_prefixes(self):
        previous, current = self.data["matched"]
        self.assertTrue(all(compare_coding(previous, current).values()))
        prefixes = {
            r["prompt_sha256"]: r["prefix_512_sha256"]
            for r in self.data["generation"]["current"]["requests"]
        }
        for trial in current["coding"]["tps"]["rounds"]:
            for r in trial["requests"]:
                self.assertEqual(r["answer_chars"], 0)
                self.assertEqual(prefixes[r["prompt_sha256"]], r["token_sha256"])

    def test_generation_windows(self):
        servers = {s["label"] for s in self.data["servers"] if s["status"] == "complete"}
        for trial in self.data["generation"].values():
            self.assertIn(trial["server"], servers)
            self.assertEqual(len(trial["requests"]), len(trial["tasks"]) * trial["runs"])
            for r in trial["requests"]:
                marks = r["boundaries"]
                self.assertNotIn("text", r)
                self.assertEqual(marks[-1]["count"], r["completion_tokens"])
                self.assertEqual(bool(r["answer_chars"]), r["first_answer_s"] is not None)
                self.assertAlmostEqual(r["overall"]["tok_s"], r["decode_tps"])
                self.assertEqual(
                    r["windows"],
                    [window_summary(a, b, b is marks[-1]) for a, b in itertools.pairwise(marks)],
                )

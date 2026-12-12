"""Render timing and quality counts from a bench_5x result or compressed archive."""

import argparse
import gzip
import json
import math
import statistics
from pathlib import Path


def workloads(config):
    for key, value in config.items():
        if key == "concurrency":
            for level, stats in value.items():
                yield "c" + level, stats
        elif key in ("coding", "sampled") or key.startswith("decode_"):
            yield key, value["tps"]
        elif key == "mixed":
            yield key, value["active_chat_tps"]
        elif key.startswith("prefill_"):
            yield key, value


def fmt(number):
    return "—" if number is None else f"{number:.2f}"


def rows(data):
    for config in data["configs"]:
        for name, stats in workloads(config):
            valid = [row for row in stats["rounds"] if row["valid"]]
            requests = [
                request
                for row in valid
                for request in row["requests"]
                if request["task"] != "overlapping-prefill"
            ]
            times = sorted(request["total_s"] for request in requests)
            tail = times[math.ceil(len(times) * 0.95) - 1] if times else None
            steps = [row["step_ms"] for row in valid if row.get("step_ms") is not None]
            yield [
                config["label"].replace("|", "\\|"),
                name,
                ", ".join(map(str, sorted({r["completion_tokens"] for r in requests}))) or "—",
                f"{len(valid)}/{config['runs']}",
                fmt(statistics.median(row["tps"] for row in valid) if valid else None),
                fmt(stats["mean"]),
                fmt(stats["ci95"]),
                fmt(tail),
                fmt(statistics.median(steps) if steps else None),
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as source:
        data = json.load(source)
    print(
        "| Run | Workload | Output tokens | Valid rounds | Median tok/s | Mean tok/s | ±95% CI | p95 request s | Median step ms |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows(data):
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

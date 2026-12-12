"""EOS-enabled SQL correctness smoke test. Run with python3 -m scripts.check_quality."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from scripts.bench_5x import get_json, stream_chat

SCHEMA = "CREATE TABLE events(id INTEGER PRIMARY KEY, user_id INTEGER, amount INTEGER)"
ROWS = [
    [(1, 4, 9), (2, 3, 5), (3, 4, 9), (4, 3, -5), (5, 2, 0)],
    [(4, 1, 1), (1, 2, 2), (2, 2, -3), (3, 2, 2), (5, 1, -9), (6, 4, 8)],
]
CASES = {
    "totals": (
        "Return user_id and total amount for users with positive totals, ordered by user_id.",
        [[(4, 18)], [(2, 1), (4, 8)]],
    ),
    "latest": (
        "Return user_id and amount for the event with largest id per user, ordered by user_id.",
        [[(2, 0), (3, -5), (4, 9)], [(1, -9), (2, 2), (4, 8)]],
    ),
    "rank": (
        "Return id of the largest amount per user. Break ties by smallest id. Order results by id.",
        [[(1,), (2,), (5,)], [(1,), (4,), (6,)]],
    ),
    "running": (
        "Return id and running sum of amount within each user in increasing id order. Sort output by id.",
        [[(1, 9), (2, 5), (3, 18), (4, 0), (5, 0)], [(1, 2), (2, -1), (3, 1), (4, 1), (5, -8), (6, 8)]],
    ),
}


def authorize(action, name, function, db, source):
    if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and name == "events"):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function in {
        "sum",
        "max",
        "min",
        "count",
        "row_number",
        "rank",
        "first_value",
        "last_value",
        "coalesce",
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def check_query(query, expected):
    """Only allow a bounded read of the in-memory fixture with a small set of functions."""
    for rows, answers in zip(ROWS, expected, strict=True):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(SCHEMA)
            db.executemany("INSERT INTO events VALUES (?, ?, ?)", rows)
            db.execute("PRAGMA query_only=ON")
            db.set_authorizer(authorize)
            db.set_progress_handler(lambda: 1, 50_000)
            try:
                if db.execute(query).fetchmany(len(answers) + 1) != answers:
                    return False
            except sqlite3.Error:
                return False
    return True


def run(base_url, path, max_tokens, thinking_budget=None):
    model = get_json(base_url + "/models")["data"][0]["id"]
    results = []
    for task, (question, expected) in CASES.items():
        prompt = f"Given SQLite schema {SCHEMA}. {question} Output only one SELECT query, no Markdown."
        response = stream_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            ignore_eos=False,
            reasoning_effort="none",
            thinking_budget=thinking_budget,
        )
        query = response.pop("text").strip()
        passed = (
            response["finish_reason"] == "stop"
            and not response["repeated"]
            and check_query(query, expected)
        )
        results.append(dict(task=task, passed=passed, **response))
        print(
            task, "pass" if passed else "fail", response["finish_reason"], response["completion_tokens"]
        )
    data = {
        "model": model,
        "max_tokens": max_tokens,
        "thinking_budget": thinking_budget,
        "results": results,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    return all(item["passed"] for item in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not run(args.base_url.rstrip("/"), args.out, args.max_tokens, args.thinking_budget):
        raise SystemExit("One or more SQL checks failed")

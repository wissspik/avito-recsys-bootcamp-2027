"""Integration checks: cutoff isolation, deterministic batching and legal output."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


def run(*args):
    subprocess.run(
        [sys.executable, "-B", str(SRC / "inference.py"), *map(str, args)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main():
    with tempfile.TemporaryDirectory(prefix="i2i-test-") as tmp:
        root = Path(tmp)
        data = root / "data"
        data.mkdir()
        pd.DataFrame(
            {
                "item_id": range(1, 21),
                "microcat_id": [1] * 20,
                "region_id": [2] * 20,
                "location_id": [3] * 20,
            }
        ).to_parquet(data / "catalog.parquet")
        events = []
        for user in range(1, 10):
            for item in range(1, 17):
                events.append((user, item, "view", item * 100, 1, 3, 2))
        events.append((1, 3, "first_text_message", 1700, 1, 3, 2))
        cols = [
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
            "microcat_id",
            "location_id",
            "region_id",
        ]
        history = pd.DataFrame(events, columns=cols)
        history.to_parquet(data / "history.parquet")
        pd.DataFrame(
            {
                "request_id": ["a", "b"],
                "user_id": [1, 2],
                "anchor_item_id": [1, 2],
                "anchor_view_offset_us": [100, 200],
            }
        ).to_parquet(data / "requests.parquet")
        common = [
            "--data",
            data,
            "--main-only",
            "--graph",
            "--cutoff-us",
            2000,
            "--threads",
            2,
            "--memory",
            "1GB",
        ]
        run(*common, "--out", root / "first", "--batch", 1, "--pool-output", root / "pool")
        # A future contact would exclude item 4 if history filtering leaked.
        future = pd.DataFrame(
            [(1, 4, "first_text_message", 3000, 1, 3, 2), (2, 20, "favorite", 4000, 1, 3, 2)],
            columns=cols,
        )
        pd.concat([history, future]).to_parquet(data / "history.parquet")
        run(*common, "--out", root / "second", "--batch", 2)
        assert (root / "first/answer.csv").read_bytes() == (root / "second/answer.csv").read_bytes()
        with (root / "first/answer.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row, anchor in zip(rows, [1, 2]):
            items = list(map(int, row["item_ids"].split()))
            assert len(items) == 10 and len(set(items)) == 10 and anchor not in items
            assert all(1 <= item <= 20 for item in items)
            if row["request_id"] == "a":
                assert 3 not in items
        from ranking import features, fit_ranker, rank_pool

        pool = pd.concat([pd.read_parquet(p) for p in (root / "pool").glob("*.parquet")])
        assert {"multi_signal", "multi_total", "multi_support"} <= set(features(pool, 0, 5, 15))
        truth = {rid: {int(group.item_id.iloc[-1])} for rid, group in pool.groupby("request_id")}
        model = fit_ranker(pool, truth, (0, 5, 15), dict(iterations=3, depth=2, learning_rate=0.1))
        assert model is not None
        assert len(rank_pool(model, pool, 0, 5, 15)) == 20
    print("PASS: cutoff isolation, batch-independent CSV, legal recommendations, CatBoost ranker")


if __name__ == "__main__":
    main()

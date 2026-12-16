"""Chronological pseudo-requests with 24h future first-contact labels (DuckDB, no full-history pandas)."""

import argparse, json, time
from pathlib import Path
import duckdb

DAY = 86_400_000_000


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--max-queries", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--memory", default="4GB")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.days < 1 or a.max_queries < 1 or a.threads < 1:
        p.error("positive days, queries and threads required")
    a.out.mkdir(parents=True, exist_ok=True)
    tdir = a.out / "tmp"
    tdir.mkdir(exist_ok=True)
    d = a.data.resolve()
    c = duckdb.connect(str(a.out / "validation.duckdb"))
    c.execute("SET memory_limit=" + q(a.memory))
    c.execute(f"SET threads={a.threads}")
    c.execute("SET temp_directory=" + q(tdir.as_posix()))
    c.execute("SET preserve_insertion_order=false")

    def run(s, label):
        t = time.monotonic()
        print(time.strftime("%H:%M:%S"), label, flush=True)
        c.execute(s)
        print(f"{time.monotonic()-t:.1f}s", flush=True)

    c.execute(
        f"CREATE OR REPLACE VIEW history AS SELECT * FROM read_parquet({q((d/'history.parquet').as_posix())})"
    )
    c.execute(
        f"CREATE OR REPLACE VIEW catalog AS SELECT * FROM read_parquet({q((d/'catalog.parquet').as_posix())})"
    )
    end = c.execute("SELECT max(event_time_offset_us) FROM history").fetchone()[0]
    cut = int(end) - a.days * DAY
    horizon = cut + DAY
    run(
        f"""CREATE OR REPLACE TABLE future_raw AS
    SELECT DISTINCT h.user_id,h.item_id,c.microcat_id,c.region_id
    FROM history h JOIN catalog c USING(item_id)
    WHERE h.event_type='first_text_message' AND h.event_time_offset_us>({cut}) AND h.event_time_offset_us<=({horizon})""",
        "Future first contacts",
    )
    run(
        f"""CREATE OR REPLACE TABLE prior AS SELECT DISTINCT h.user_id,h.item_id
    FROM history h JOIN future_raw f USING(user_id,item_id)
    WHERE h.event_type='first_text_message' AND h.event_time_offset_us<=({cut})""",
        "Exclude prior contacts",
    )
    run(
        """CREATE OR REPLACE TABLE future AS SELECT f.* FROM future_raw f ANTI JOIN prior x USING(user_id,item_id)""",
        "Legal future contacts",
    )
    # Sample group identities before anchoring, only from positive groups; this estimates conditional quality.
    run(
        f"""CREATE OR REPLACE TABLE val_groups AS SELECT DISTINCT user_id,microcat_id,region_id
    FROM future ORDER BY hash(user_id,microcat_id,region_id,{a.seed}), user_id,microcat_id,region_id LIMIT {a.max_queries*3}""",
        "Deterministic sample of positive groups",
    )
    run(
        f"""CREATE OR REPLACE TABLE anchor AS SELECT h.user_id,h.item_id anchor_item_id,h.event_time_offset_us anchor_view_offset_us,g.microcat_id,g.region_id
    FROM history h JOIN val_groups g USING(user_id,microcat_id,region_id)
    JOIN catalog c ON h.item_id=c.item_id AND c.microcat_id=g.microcat_id AND c.region_id=g.region_id
    WHERE h.event_type='view' AND h.event_time_offset_us<=({cut})
    QUALIFY row_number() over(partition by h.user_id,g.microcat_id,g.region_id ORDER BY h.event_time_offset_us DESC,h.item_id)=1""",
        "Choose latest pre-cutoff view per positive group",
    )
    run(
        f"""CREATE OR REPLACE TABLE selected AS
    SELECT DISTINCT a.* FROM anchor a JOIN future f USING(user_id,microcat_id,region_id)
    WHERE a.anchor_item_id<>f.item_id
    ORDER BY hash(a.user_id,a.microcat_id,a.region_id,{a.seed}),a.user_id,a.microcat_id,a.region_id LIMIT {a.max_queries}""",
        "Select nonempty legal relevance queries",
    )
    c.execute(
        f"""CREATE OR REPLACE TABLE queries AS
    SELECT 'val_{a.days}_'||user_id::VARCHAR||'_'||anchor_item_id::VARCHAR AS request_id,user_id,anchor_item_id,anchor_view_offset_us,microcat_id,region_id FROM selected"""
    )
    c.execute(
        """CREATE OR REPLACE TABLE truth AS SELECT DISTINCT s.request_id,f.item_id FROM queries s JOIN future f USING(user_id,microcat_id,region_id) WHERE f.item_id<>s.anchor_item_id"""
    )
    n = c.execute("SELECT count(*) FROM queries").fetchone()[0]
    labels = c.execute("SELECT count(*) FROM truth").fetchone()[0]
    if n == 0:
        raise ValueError("No validation queries")
    rpath = a.out / "requests.parquet"
    tpath = a.out / "truth.parquet"
    c.execute(
        f"COPY (SELECT request_id,user_id,anchor_item_id,anchor_view_offset_us FROM queries ORDER BY request_id) TO {q(rpath.as_posix())} (FORMAT PARQUET)"
    )
    c.execute(
        f"COPY (SELECT * FROM truth ORDER BY request_id,item_id) TO {q(tpath.as_posix())} (FORMAT PARQUET)"
    )
    info = {
        "cutoff_us": cut,
        "horizon_end_us": horizon,
        "queries": n,
        "positives": labels,
        "seed": a.seed,
        "selection": "Positive-query conditional, latest known active pre-cutoff view; current catalog proxy.",
    }
    (a.out / "split.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Independent streaming check for real submission CSV (does not load entire dataset into pandas)."""

import argparse, json, hashlib
from pathlib import Path
import duckdb


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--answer", type=Path, required=True)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--memory", default="4GB")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    root = a.data.resolve()
    ans = a.answer.resolve()
    c = duckdb.connect()
    c.execute("SET memory_limit=" + q(a.memory))
    c.execute(f"SET threads={a.threads}")
    tmp = ans.parent / "validate_tmp"
    tmp.mkdir(exist_ok=True)
    c.execute("SET temp_directory=" + q(tmp.as_posix()))
    c.execute(
        f"CREATE VIEW history AS SELECT * FROM read_parquet({q((root/'history.parquet').as_posix())})"
    )
    c.execute(
        f"CREATE VIEW catalog AS SELECT * FROM read_parquet({q((root/'catalog.parquet').as_posix())})"
    )
    r = root / ("requests_extra.parquet" if a.extra else "requests.parquet")
    c.execute(
        f"CREATE TABLE req AS SELECT file_row_number AS ordinal,* FROM read_parquet({q(r.as_posix())},file_row_number=true)"
    )
    with ans.open("r", encoding="utf-8", newline="") as f:
        if f.readline().rstrip("\r\n") != "request_id,item_ids":
            raise ValueError("Invalid UTF-8 header")
    c.execute(
        f"CREATE TABLE answer AS SELECT row_number() over ()-1 AS ordinal,* FROM read_csv({q(ans.as_posix())},header=true,all_varchar=true)"
    )

    def count(s):
        return int(c.execute(s).fetchone()[0])

    n = count("SELECT count(*) FROM req")
    rows = count("SELECT count(*) FROM answer")
    excess = count("SELECT count(*) FROM answer a ANTI JOIN req r USING(request_id)")
    missing = count("SELECT count(*) FROM req r ANTI JOIN answer a USING(request_id)")
    duplicate = count(
        "SELECT count(*) FROM (SELECT request_id FROM answer GROUP BY 1 HAVING count(*)>1)"
    )
    order = count(
        "SELECT count(*) FROM req r JOIN answer a USING(request_id) WHERE a.ordinal<>r.ordinal"
    )
    syntax = count(
        "SELECT count(*) FROM answer WHERE item_ids IS NOT NULL AND item_ids<>'' AND NOT regexp_full_match(item_ids,'-?[0-9]+( -?[0-9]+)*')"
    )
    if rows != n or excess or missing or duplicate or order or syntax:
        raise ValueError(
            f"CSV coverage/format failure: {rows=} {n=} {excess=} {missing=} {duplicate=} {order=} {syntax=}"
        )
    c.execute("""CREATE TABLE pred AS SELECT a.request_id, TRY_CAST(s AS BIGINT) AS item_id
    FROM answer a, unnest(string_split(coalesce(a.item_ids,''),' ')) AS u(s) WHERE s<>''""")
    if count("SELECT count(*) FROM pred WHERE item_id IS NULL"):
        raise ValueError("Bad integer ID")
    c.execute("CREATE TABLE a0 AS SELECT DISTINCT r.anchor_item_id item_id FROM req r")
    c.execute(
        "CREATE TABLE a1 AS SELECT c.item_id,c.microcat_id,c.location_id,c.region_id FROM catalog c JOIN a0 USING(item_id)"
    )
    c.execute("CREATE TABLE a2 AS SELECT a0.item_id FROM a0 ANTI JOIN a1 USING(item_id)")
    c.execute(
        """CREATE TABLE anchors AS SELECT * FROM a1 UNION ALL SELECT h.item_id,h.microcat_id,h.location_id,h.region_id
    FROM history h JOIN a2 USING(item_id) QUALIFY row_number() over(partition by h.item_id ORDER BY event_time_offset_us DESC,microcat_id DESC,region_id DESC,location_id DESC)=1"""
    )
    # Normalize columns of catalog from supplied schema; anchor joins use names.
    c.execute(
        """CREATE TABLE pred_user AS SELECT p.request_id,p.item_id,r.user_id,r.anchor_item_id FROM pred p JOIN req r USING(request_id)"""
    )
    bad = count(
        """SELECT count(*) FROM pred_user p LEFT JOIN catalog c ON c.item_id=p.item_id LEFT JOIN anchors a ON a.item_id=p.anchor_item_id
      WHERE c.item_id IS NULL OR a.item_id IS NULL OR c.microcat_id IS DISTINCT FROM a.microcat_id OR c.region_id IS DISTINCT FROM a.region_id OR p.item_id=p.anchor_item_id"""
    )
    contacts = count(
        """SELECT count(*) FROM (SELECT DISTINCT p.request_id,p.item_id FROM pred_user p JOIN history h USING(user_id,item_id) WHERE h.event_type='first_text_message')"""
    )
    repeats = count(
        "SELECT count(*) FROM (SELECT request_id,item_id FROM pred GROUP BY 1,2 HAVING count(*)>1)"
    )
    oversize = count(
        "SELECT count(*) FROM (SELECT request_id FROM pred GROUP BY 1 HAVING count(*)>10)"
    )
    if bad or contacts or repeats or oversize:
        raise ValueError(f"Invalid recommendations: {bad=} {contacts=} {repeats=} {oversize=}")
    c.execute(
        """CREATE TABLE shorter AS SELECT r.request_id,r.user_id,r.anchor_item_id,a.microcat_id,a.region_id,count(p.item_id) n FROM req r LEFT JOIN anchors a ON r.anchor_item_id=a.item_id LEFT JOIN pred p USING(request_id) GROUP BY ALL HAVING count(p.item_id)<10"""
    )
    short = count("SELECT count(*) FROM shorter")
    unknown = count("SELECT count(*) FROM shorter WHERE microcat_id IS NULL OR region_id IS NULL")
    if short:
        c.execute(
            """CREATE TABLE short_contacts AS SELECT DISTINCT h.user_id,h.item_id FROM history h JOIN (SELECT DISTINCT user_id FROM shorter) u USING(user_id) WHERE h.event_type='first_text_message'"""
        )
        unjustified = count("""SELECT count(*) FROM (
        SELECT s.request_id,s.n,count(c.item_id) eligible
        FROM shorter s JOIN catalog c USING(microcat_id,region_id)
        ANTI JOIN short_contacts k ON k.user_id=s.user_id AND k.item_id=c.item_id
        WHERE c.item_id<>s.anchor_item_id GROUP BY 1,2 HAVING s.n<least(10,count(c.item_id)))""")
        if unjustified:
            raise ValueError(f"{unjustified} lists too short despite eligible items")
    size = ans.stat().st_size
    if not a.extra and size > 5_000_000:
        raise ValueError(f"Stepik file exceeds 5 MB: {size}")
    with ans.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(rows=n, short=short, unknown=unknown, bytes=size, sha256=sha, invalid=0)
    print(json.dumps(result, indent=2), flush=True)
    if a.report:
        a.report.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

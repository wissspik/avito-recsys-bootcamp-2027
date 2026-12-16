"""Memory-bounded retrieval for the full Avito dataset. CPU, DuckDB, deterministic score and filtering."""

from __future__ import annotations
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import duckdb


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--memory", default="4GB")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=10000)
    p.add_argument("--main-only", action="store_true")
    p.add_argument(
        "--only-export-main",
        action="store_true",
        help="Keep full prepared request population but only write answer.csv (reproducibility check)",
    )
    p.add_argument("--group-top", type=int, default=160)
    p.add_argument("--loc-top", type=int, default=80)
    p.add_argument("--personal-top", type=int, default=80)
    p.add_argument("--half-life", type=float, default=3.0)
    p.add_argument("--location-weight", type=float, default=1.2)
    p.add_argument("--personal-weight", type=float, default=2.2)
    p.add_argument("--graph-weight", type=float, default=3.0)
    p.add_argument("--graph", action="store_true", help="Build a bounded co-visitation graph")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse prepared tables for exactly the same data/settings",
    )
    p.add_argument("--cutoff-us", type=int)
    p.add_argument("--requests-file", type=Path)
    p.add_argument("--pool-output", type=Path)
    p.add_argument("--ranker-model", type=Path)
    p.add_argument("--reuse-graph", action="store_true")
    p.add_argument("--graph-user-cap", type=int, default=48)
    p.add_argument("--graph-profile-cap", type=int, default=48)
    p.add_argument("--candidate-budget", type=int, default=200)
    a = p.parse_args()
    if (
        a.threads < 1
        or a.batch < 1
        or a.half_life <= 0
        or min(a.group_top, a.loc_top, a.personal_top) < 10
    ):
        p.error("invalid limits")
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "tmp"
    tmp.mkdir(exist_ok=True)
    db = a.out / "work.duckdb"
    c = duckdb.connect(str(db))
    c.execute("SET memory_limit=" + q(a.memory))
    c.execute("SET threads=" + str(a.threads))
    c.execute("SET temp_directory=" + q(tmp.as_posix()))
    c.execute("SET preserve_insertion_order=false")
    data = a.data.resolve()
    cat = (data / "catalog.parquet").as_posix()
    hist = (data / "history.parquet").as_posix()
    rp = (a.requests_file.resolve() if a.requests_file else data / "requests.parquet").as_posix()
    ep = (data / "requests_extra.parquet").as_posix()

    def sql(statement, label=None):
        t = time.monotonic()
        if label:
            log(label)
        c.execute(statement)
        if label:
            log(f"{label} finished in {time.monotonic()-t:.1f}s")

    spec = dict(
        version=4,
        data=str(data),
        main_only=a.main_only,
        half_life=a.half_life,
        group_top=a.group_top,
        loc_top=a.loc_top,
        personal_top=a.personal_top,
        cutoff=a.cutoff_us,
        requests_file=rp,
        graph_user_cap=a.graph_user_cap,
        graph_profile_cap=a.graph_profile_cap,
    )
    if a.reuse:
        old = json.loads((a.out / "prepared.json").read_text())
        if old != spec:
            raise ValueError("Reuse settings or input path differ")
        log("Reusing prepared tables")
    else:
        sql(
            f"CREATE OR REPLACE VIEW raw_catalog AS SELECT item_id,microcat_id,region_id,location_id FROM read_parquet({q(cat)})"
        )
        cut_filter = "" if a.cutoff_us is None else f" WHERE event_time_offset_us<={a.cutoff_us}"
        sql(
            f"CREATE OR REPLACE VIEW history AS SELECT user_id,item_id,event_type,event_time_offset_us,microcat_id,region_id,location_id FROM read_parquet({q(hist)})"
            + cut_filter
        )
        sql(
            f"CREATE OR REPLACE TABLE req_main AS SELECT file_row_number AS ordinal, request_id::VARCHAR request_id,user_id,anchor_item_id,anchor_view_offset_us FROM read_parquet({q(rp)},file_row_number=true)"
        )
        extra = Path(ep).exists() and not a.main_only
        if extra:
            sql(
                f"CREATE OR REPLACE TABLE req_extra AS SELECT file_row_number AS ordinal, request_id::VARCHAR request_id,user_id,anchor_item_id,anchor_view_offset_us FROM read_parquet({q(ep)},file_row_number=true)"
            )
            sql(
                "CREATE OR REPLACE TABLE req AS SELECT DISTINCT request_id,user_id,anchor_item_id,anchor_view_offset_us FROM (SELECT * EXCLUDE(ordinal) FROM req_main UNION ALL SELECT * EXCLUDE(ordinal) FROM req_extra)"
            )
        else:
            sql("CREATE OR REPLACE TABLE req AS SELECT * EXCLUDE(ordinal) FROM req_main")
        if c.execute(
            "SELECT count(*) FROM (SELECT request_id FROM req GROUP BY 1 HAVING count(*)>1)"
        ).fetchone()[0]:
            raise ValueError("Inconsistent duplicate request_id")
        sql("CREATE OR REPLACE TABLE anchors AS SELECT DISTINCT anchor_item_id item_id FROM req")
        sql(
            "CREATE OR REPLACE TABLE anchor_meta_active AS SELECT c.* FROM raw_catalog c JOIN anchors a USING(item_id)",
            "Find active anchors",
        )
        sql(
            "CREATE OR REPLACE TABLE missing_anchor AS SELECT a.item_id FROM anchors a ANTI JOIN anchor_meta_active m USING(item_id)"
        )
        if c.execute("SELECT count(*) FROM missing_anchor").fetchone()[0]:
            sql(
                """CREATE OR REPLACE TABLE anchor_meta AS
                SELECT * FROM anchor_meta_active UNION ALL
                SELECT h.item_id,h.microcat_id,h.region_id,h.location_id
                FROM history h JOIN missing_anchor a USING(item_id)
                QUALIFY row_number() over(partition by h.item_id order by event_time_offset_us desc,microcat_id desc,region_id desc,location_id desc)=1""",
                "Resolve inactive anchors",
            )
        else:
            sql("CREATE OR REPLACE TABLE anchor_meta AS SELECT * FROM anchor_meta_active")
        sql("""CREATE OR REPLACE TABLE request_context AS
               SELECT r.*, m.microcat_id,m.region_id,m.location_id
               FROM req r LEFT JOIN anchor_meta m ON r.anchor_item_id=m.item_id""")
        sql(
            "CREATE OR REPLACE TABLE groups AS SELECT DISTINCT microcat_id,region_id FROM request_context WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL"
        )
        sql(
            "CREATE OR REPLACE TABLE catalog AS SELECT c.* FROM raw_catalog c JOIN groups g USING(microcat_id,region_id)",
            "Restrict catalog to requested groups",
        )
        sql("CREATE OR REPLACE TABLE users AS SELECT DISTINCT user_id FROM req")
        sql(
            "CREATE OR REPLACE TABLE user_groups AS SELECT DISTINCT user_id,microcat_id,region_id FROM request_context WHERE microcat_id IS NOT NULL"
        )
        cutoff = c.execute("SELECT max(event_time_offset_us) FROM history").fetchone()[0] or 0
        log(
            f"Common cutoff reference: {cutoff}; catalog subset: {c.execute('SELECT count(*) FROM catalog').fetchone()[0]:,}; unique requests: {c.execute('SELECT count(*) FROM req').fetchone()[0]:,}"
        )
        decay = f"power(2,(h.event_time_offset_us::DOUBLE-({float(cutoff)}))/{a.half_life*86400000000.0})"
        weight = (
            "CASE h.event_type WHEN 'first_text_message' THEN 5 WHEN 'favorite' THEN 3 ELSE 1 END"
        )
        # Quantization before summing makes population scores independent of partition scheduling.
        sql(
            f"""CREATE OR REPLACE TABLE hist_pop AS
             SELECT h.item_id,SUM(CAST(1000*({weight})*({decay}) AS BIGINT))::BIGINT strength,
             count(*) FILTER(WHERE h.event_type='view') views,
             count(*) FILTER(WHERE h.event_type='favorite') favorites,
             count(*) FILTER(WHERE h.event_type='first_text_message') messages,
             count(*) FILTER(WHERE h.event_type='view' AND h.event_time_offset_us>({cutoff-86400000000})) recent_views,
             count(*) FILTER(WHERE h.event_type='first_text_message' AND h.event_time_offset_us>({cutoff-86400000000})) recent_messages,
             max(h.event_time_offset_us) last_event
             FROM history h JOIN catalog c USING(item_id)
             GROUP BY h.item_id""",
            "Weighted item popularity",
        )
        sql(
            """CREATE OR REPLACE TABLE item_pop AS
               SELECT c.*,ln(1+coalesce(p.strength,0)/1000.0) pop, coalesce(p.views,0) views,coalesce(p.favorites,0) favorites,coalesce(p.messages,0) messages,coalesce(p.recent_views,0) recent_views,coalesce(p.recent_messages,0) recent_messages,p.last_event
               FROM catalog c LEFT JOIN hist_pop p USING(item_id)""",
            "Attach popularity to active catalog",
        )
        sql(
            f"""CREATE OR REPLACE TABLE group_top AS SELECT * FROM item_pop
             QUALIFY row_number() over(partition by microcat_id,region_id order by pop desc,item_id)<= {a.group_top}""",
            "Top regional items",
        )
        sql(
            f"""CREATE OR REPLACE TABLE loc_top AS SELECT * FROM item_pop
             QUALIFY row_number() over(partition by microcat_id,region_id,location_id order by pop desc,item_id)<= {a.loc_top}""",
            "Top local items",
        )
        sql(
            """CREATE OR REPLACE TABLE contacts AS
               SELECT DISTINCT h.user_id,h.item_id FROM history h JOIN users u USING(user_id)
               WHERE h.event_type='first_text_message'""",
            "Prior-contact exclusion index",
        )
        personal_decay = (
            f"power(2,(h.event_time_offset_us::DOUBLE-({float(cutoff)}))/{2*86400000000.0})"
        )
        sql(
            f"""CREATE OR REPLACE TABLE personal_stats AS
            SELECT h.user_id,h.item_id, g.microcat_id,g.region_id,
            MAX(CASE h.event_type WHEN 'favorite' THEN 2.0 ELSE 1.0 END * {personal_decay}) AS signal,
            count(*) FILTER(WHERE h.event_type='view') views,count(*) FILTER(WHERE h.event_type='favorite') favorites,max(h.event_time_offset_us) last_event,max(h.event_time_offset_us) FILTER(WHERE h.event_type='favorite') last_fav
            FROM history h JOIN user_groups g USING(user_id,microcat_id,region_id)
            JOIN catalog c ON h.item_id=c.item_id AND c.microcat_id=g.microcat_id AND c.region_id=g.region_id
            WHERE h.event_type IN ('view','favorite') GROUP BY 1,2,3,4""",
            "Personal event features",
        )
        sql(
            f"""CREATE OR REPLACE TABLE personal_top AS SELECT * FROM personal_stats
          QUALIFY row_number() over(partition by user_id,microcat_id,region_id ORDER BY signal DESC,item_id)<= {a.personal_top}""",
            "Personal candidate lists",
        )
        sql(
            """CREATE OR REPLACE TABLE user_stats AS
             SELECT user_id,microcat_id,region_id,sum(views) views,sum(favorites) favorites,count(*) distinct_items,max(last_event) latest
             FROM personal_stats GROUP BY 1,2,3""",
            "User-group feature index",
        )
        (a.out / "prepared.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    use_graph = False
    if a.graph:
        # Seeds and their weights use only the already cutoff-filtered history.
        sql(
            """CREATE OR REPLACE TABLE personal_seeds AS SELECT * FROM personal_stats
            QUALIFY row_number() over(partition by user_id,microcat_id,region_id
            ORDER BY signal DESC,last_event DESC,item_id)<=5""",
            "Select personal i2i seeds",
        )
        sql("""CREATE OR REPLACE TABLE anchor_meta AS
            SELECT * FROM anchor_meta UNION ALL
            SELECT c.item_id,c.microcat_id,c.region_id,c.location_id FROM catalog c
            JOIN (SELECT DISTINCT item_id FROM personal_seeds) s USING(item_id)
            ANTI JOIN anchor_meta a USING(item_id)""")
        from graph import compute_graph

        if not a.reuse_graph:
            compute_graph(
                c,
                cat,
                hist,
                req_table="req",
                output_table="graph_candidates",
                user_cap=a.graph_user_cap,
                profile_cap=a.graph_profile_cap,
            )
        else:
            log("Reusing graph candidates")
            c.execute("SELECT count(*) FROM graph_candidates").fetchone()
        use_graph = True
        sql(
            """CREATE OR REPLACE TABLE personal_graph AS
            WITH edges AS (
                SELECT s.user_id,s.microcat_id,s.region_id,g.item_id,
                    max(s.signal/sqrt(g.rank)) signal,
                    sum(CAST(1000000*s.signal/sqrt(g.rank) AS BIGINT))/1000000.0 total,
                    count(*) support
                FROM personal_seeds s JOIN graph_candidates g ON g.anchor_item_id=s.item_id
                GROUP BY 1,2,3,4
            ) SELECT * FROM edges QUALIFY row_number() over(
                partition by user_id,microcat_id,region_id ORDER BY signal DESC,total DESC,item_id)<=200
            """,
            "Personal multi-seed i2i candidates",
        )
    score = f"pop + {a.location_weight}*local + {a.personal_weight}*personal + {a.graph_weight}*graph_signal"
    graph_union = (
        """
        UNION ALL
        SELECT r.request_id,g.item_id,c.pop, (c.location_id=r.location_id)::INT, 0.0,1.0/sqrt(g.rank)
        FROM batch r JOIN graph_candidates g ON g.anchor_item_id=r.anchor_item_id
        JOIN item_pop c ON g.item_id=c.item_id AND c.microcat_id=r.microcat_id AND c.region_id=r.region_id
        UNION ALL
        SELECT r.request_id,g.item_id,c.pop,(c.location_id=r.location_id)::INT,0.0,g.signal
        FROM batch r JOIN personal_graph g USING(user_id,microcat_id,region_id)
        JOIN item_pop c ON c.item_id=g.item_id
    """
        if use_graph
        else ""
    )
    build = f"""CREATE OR REPLACE TEMP TABLE top AS WITH candidates AS (
        SELECT r.request_id,c.item_id,c.pop,(c.location_id=r.location_id)::INT AS local,0.0 AS personal,0.0 AS graph_signal
        FROM batch r JOIN group_top c USING(microcat_id,region_id)
        UNION ALL
        SELECT r.request_id,c.item_id,c.pop,1,0.0,0.0 FROM batch r JOIN loc_top c USING(microcat_id,region_id,location_id)
        UNION ALL
        SELECT r.request_id,c.item_id,c.pop,(c.location_id=r.location_id)::INT,p.signal,0.0
        FROM batch r JOIN personal_top p USING(user_id,microcat_id,region_id) JOIN item_pop c ON p.item_id=c.item_id
        {graph_union}
    ), agg AS (
        SELECT request_id,item_id,MAX(pop) pop,MAX(coalesce(local,0)) AS local,MAX(personal) personal,MAX(graph_signal) graph_signal
        FROM candidates GROUP BY 1,2
    ), eligible AS (
        SELECT c.* FROM agg c JOIN batch r USING(request_id)
        ANTI JOIN contacts x ON x.user_id=r.user_id AND x.item_id=c.item_id
        WHERE c.item_id<>r.anchor_item_id
    ) SELECT request_id,item_id,row_number() over(partition by request_id order by {score} desc,item_id) AS pos
    FROM eligible QUALIFY pos<=10"""
    pool_sql = build.replace(
        "CREATE OR REPLACE TEMP TABLE top AS", "CREATE OR REPLACE TEMP TABLE eligible_pool AS"
    )
    pool_sql = (
        pool_sql.split(
            ") SELECT request_id,item_id,row_number() over(partition by request_id order by"
        )[0]
        + ") SELECT * FROM eligible"
    )
    cutoff_ref = c.execute("SELECT max(event_time_offset_us) FROM history").fetchone()[0] or 0

    def enrich(source):
        graph_fields = (
            "ln(1+coalesce(g.score,0))::FLOAT graph_score,ln(1+coalesce(g.support,0))::FLOAT graph_support,ln(1+coalesce(g.contact_support,0))::FLOAT graph_contact_support,ln(1+coalesce(g.forward_support,0))::FLOAT graph_forward_support,ln(1+coalesce(g.forward_strength,0))::FLOAT graph_forward_strength"
            if use_graph
            else "0::FLOAT graph_score,0::FLOAT graph_support,0::FLOAT graph_contact_support,0::FLOAT graph_forward_support,0::FLOAT graph_forward_strength"
        )
        graph_join = (
            "LEFT JOIN graph_candidates g ON g.anchor_item_id=r.anchor_item_id AND g.item_id=e.item_id LEFT JOIN personal_graph pg ON pg.user_id=r.user_id AND pg.microcat_id=r.microcat_id AND pg.region_id=r.region_id AND pg.item_id=e.item_id"
            if use_graph
            else ""
        )
        graph_fields += (
            ",coalesce(pg.signal,0)::FLOAT multi_signal,ln(1+coalesce(pg.total,0))::FLOAT multi_total,ln(1+coalesce(pg.support,0))::FLOAT multi_support"
            if use_graph
            else ",0::FLOAT multi_signal,0::FLOAT multi_total,0::FLOAT multi_support"
        )
        return f"""SELECT e.request_id,e.item_id,e.pop::FLOAT pop,e.local::FLOAT local,e.personal::FLOAT personal,e.graph_signal::FLOAT graph_signal,
          ln(1+c.views)::FLOAT item_views,ln(1+c.favorites)::FLOAT item_favorites,ln(1+c.messages)::FLOAT item_messages,
          ln(1+c.recent_views)::FLOAT item_recent_views,ln(1+c.recent_messages)::FLOAT item_recent_messages,
          ((c.messages+0.5)/(c.views+c.messages+10))::FLOAT item_message_share,
          ((c.favorites+0.5)/(c.views+c.favorites+10))::FLOAT item_favorite_share,
          (c.recent_views/(c.views+3.0))::FLOAT item_view_trend,
          ln(1+greatest(0,coalesce((({cutoff_ref})-c.last_event)/3600000000.0,87600)))::FLOAT item_age,
          coalesce(p.signal,0)::FLOAT full_personal,
          ln(1+coalesce(p.views,0))::FLOAT user_item_views,ln(1+coalesce(p.favorites,0))::FLOAT user_item_favorites,
          ln(1+greatest(0,coalesce((({cutoff_ref})-p.last_event)/3600000000.0,87600)))::FLOAT user_item_age,
          ln(1+greatest(0,coalesce((({cutoff_ref})-p.last_fav)/3600000000.0,87600)))::FLOAT user_item_fav_age,
          ln(1+coalesce(u.views,0))::FLOAT user_group_views,ln(1+coalesce(u.favorites,0))::FLOAT user_group_favorites,
          ln(1+coalesce(u.distinct_items,0))::FLOAT user_group_distinct,
          ln(1+greatest(0,coalesce((({cutoff_ref})-r.anchor_view_offset_us)/3600000000.0,87600)))::FLOAT anchor_age,
          coalesce(ac.pop,0)::FLOAT anchor_pop,ln(1+coalesce(ac.views,0))::FLOAT anchor_views,
          ln(1+abs(coalesce(p.last_event,r.anchor_view_offset_us)-r.anchor_view_offset_us)/3600000000.0)::FLOAT user_anchor_gap,
          {graph_fields}
          FROM {source} e JOIN batch r USING(request_id) JOIN item_pop c ON e.item_id=c.item_id
          LEFT JOIN personal_stats p ON p.user_id=r.user_id AND p.item_id=e.item_id AND p.microcat_id=r.microcat_id AND p.region_id=r.region_id
          LEFT JOIN user_stats u ON u.user_id=r.user_id AND u.microcat_id=r.microcat_id AND u.region_id=r.region_id
          LEFT JOIN item_pop ac ON ac.item_id=r.anchor_item_id
          {graph_join}"""

    model = None
    if a.ranker_model:
        from ranking import load_ranker, rank_pool

        model = load_ranker(a.ranker_model)
    if a.pool_output:
        a.pool_output.mkdir(parents=True, exist_ok=True)
    summary = {}
    outputs = [("req_main", "answer.csv")]
    if not a.main_only and not a.only_export_main and Path(ep).exists():
        outputs.append(("req_extra", "answer_extra.csv"))
    for req_table, filename in outputs:
        n = c.execute(f"SELECT count(*) FROM {req_table}").fetchone()[0]
        dest = a.out / filename
        partial = dest.with_suffix(".partial")
        short = unknown = 0
        rowcount = 0
        started = time.monotonic()
        with partial.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for i in range(0, n, a.batch):
                sql(
                    f"""CREATE OR REPLACE TEMP TABLE batch AS SELECT t.ordinal,r.* FROM {req_table} t JOIN request_context r USING(request_id) WHERE t.ordinal>={i} AND t.ordinal<{i+a.batch}"""
                )
                if a.pool_output or model is not None:
                    sql(pool_sql)
                    if a.pool_output:
                        pp = a.pool_output / (req_table + "_" + str(i) + ".parquet")
                        sql(
                            f"COPY ({enrich('eligible_pool')}) TO {q(pp.as_posix())} (FORMAT PARQUET)"
                        )
                    if model is not None:
                        sql(
                            f"CREATE OR REPLACE TEMP TABLE pool_rank AS SELECT * FROM eligible_pool QUALIFY row_number() over(partition by request_id order by {score} desc,item_id)<= {a.candidate_budget}"
                        )
                        frame = c.execute(enrich("pool_rank")).df()
                        chosen = rank_pool(
                            model, frame, a.location_weight, a.personal_weight, a.graph_weight
                        )
                        c.register("ranked_result", chosen)
                        sql(
                            "CREATE OR REPLACE TEMP TABLE top AS SELECT request_id,item_id,pos FROM ranked_result"
                        )
                        c.unregister("ranked_result")
                    else:
                        sql(
                            f"CREATE OR REPLACE TEMP TABLE top AS SELECT request_id,item_id,row_number() over(partition by request_id order by {score} desc,item_id) AS pos FROM eligible_pool QUALIFY pos<=10"
                        )
                else:
                    sql(build)
                sql(
                    """CREATE OR REPLACE TEMP TABLE short AS SELECT b.request_id,b.user_id,b.anchor_item_id,b.microcat_id,b.region_id,b.location_id,
                    count(t.item_id) n FROM batch b LEFT JOIN top t USING(request_id) GROUP BY ALL HAVING count(t.item_id)<10"""
                )
                bad = c.execute("SELECT count(*) FROM short").fetchone()[0]
                if bad:
                    # For scarce top-prefix candidates, scan the valid group only for these requests.
                    sql(f"""CREATE OR REPLACE TEMP TABLE filled AS
                      SELECT s.request_id,c.item_id, s.n+row_number() over(partition by s.request_id order by c.pop+{a.location_weight}*(c.location_id=s.location_id)::INT desc,c.item_id) AS pos
                      FROM short s JOIN item_pop c USING(microcat_id,region_id)
                      ANTI JOIN contacts x ON x.user_id=s.user_id AND x.item_id=c.item_id
                      ANTI JOIN top t ON t.request_id=s.request_id AND t.item_id=c.item_id
                      WHERE c.item_id<>s.anchor_item_id QUALIFY pos<=10
                    """)
                    sql("INSERT INTO top SELECT * FROM filled")
                invalid = c.execute(
                    """SELECT count(*) FROM top t JOIN batch r USING(request_id)
                  LEFT JOIN catalog c ON t.item_id=c.item_id LEFT JOIN contacts x ON x.user_id=r.user_id AND x.item_id=t.item_id
                  WHERE c.item_id IS NULL OR c.microcat_id<>r.microcat_id OR c.region_id<>r.region_id OR t.item_id=r.anchor_item_id OR x.item_id IS NOT NULL"""
                ).fetchone()[0]
                dup = c.execute(
                    "SELECT count(*) FROM (SELECT request_id,item_id FROM top GROUP BY 1,2 HAVING count(*)>1)"
                ).fetchone()[0]
                if invalid or dup:
                    raise AssertionError(f"Bad candidates: {invalid} invalid, {dup} duplicate")
                rows = c.execute(
                    """SELECT b.request_id,coalesce(string_agg(t.item_id::VARCHAR,' ' ORDER BY t.pos),'') item_ids,count(t.item_id),b.microcat_id
                    FROM batch b LEFT JOIN top t USING(request_id) GROUP BY b.ordinal,b.request_id,b.microcat_id ORDER BY b.ordinal"""
                ).fetchall()
                for request_id, items, k, category in rows:
                    if k > 10:
                        raise AssertionError("too many")
                    if k < 10:
                        short += 1
                    if category is None:
                        unknown += 1
                    writer.writerow([request_id, items])
                    rowcount += 1
                if i % 50000 == 0 or rowcount == n:
                    log(f"{filename}: {rowcount:,}/{n:,}, {time.monotonic()-started:.1f}s")
        if rowcount != n:
            raise AssertionError("Missing request rows")
        os.replace(partial, dest)
        with dest.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        summary[filename] = dict(
            rows=n,
            short=short,
            unknown=unknown,
            bytes=dest.stat().st_size,
            sha256=digest,
            elapsed_s=round(time.monotonic() - started, 1),
        )
        log(str(summary[filename]))
    (a.out / "metrics_large.json").write_text(
        json.dumps(
            dict(
                metrics=None,
                protocol="Full input historical snapshot; no test labels",
                settings=vars(a) | {"data": str(a.data), "out": str(a.out)},
                output=summary,
            ),
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    log("Finished; results checked for active/group/contact/unique rules.")


if __name__ == "__main__":
    main()

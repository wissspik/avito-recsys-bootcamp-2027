"""Capped item-to-item co-visitation using disk-backed DuckDB. No dense I × I matrix."""
import time

def compute_graph(con,catalog_path=None,history_path=None,req_table="req",output_table="graph_candidates",user_cap=32,profile_cap=32):
    # The calling pipeline has constructed request_context, catalog, anchor_meta,
    # item_pop and history, at one common cutoff. Never use future history.
    if req_table!="req" or output_table!="graph_candidates":
        raise ValueError("use prepared req/graph_candidates tables")
    na=con.execute("SELECT count(*) FROM anchor_meta").fetchone()[0]
    if min(user_cap,profile_cap)<1: raise ValueError("Invalid graph caps")
    cutoff=con.execute("SELECT max(event_time_offset_us) FROM history").fetchone()[0] or 0
    def sql(s,label):
        t=time.monotonic();print(time.strftime("%H:%M:%S"),label,flush=True)
        con.execute(s)
        print(time.strftime("%H:%M:%S"),f"{label}: {time.monotonic()-t:.1f}s",flush=True)
    weight=f"""CAST(1000*(CASE h.event_type WHEN 'first_text_message' THEN 3.0 WHEN 'favorite' THEN 1.8 ELSE 1.0 END)*power(2,(h.event_time_offset_us::DOUBLE-({float(cutoff)}))/604800000000.0) AS BIGINT)"""
    sql(f"""CREATE OR REPLACE TABLE graph_anchor_users AS
        WITH pairs AS (
          SELECT a.item_id AS anchor_item_id,h.user_id,a.microcat_id,a.region_id,
            max({weight}) strength,max(h.event_time_offset_us) recent
          FROM history h JOIN anchor_meta a USING(item_id)
          GROUP BY 1,2,3,4
        ) SELECT * FROM pairs WHERE strength>0
        QUALIFY row_number() over(partition by anchor_item_id ORDER BY strength DESC,recent DESC,user_id)<= {user_cap}
    ""","Graph: capped anchor users")
    sql("""CREATE OR REPLACE TABLE graph_profile_groups AS SELECT DISTINCT user_id,microcat_id,region_id FROM graph_anchor_users""","Graph: user profiles needed")
    sql(f"""CREATE OR REPLACE TABLE graph_profiles AS
        WITH pairs AS (
          SELECT h.user_id,h.item_id,g.microcat_id,g.region_id,
          max({weight}) strength,max(h.event_time_offset_us) recent
          FROM history h JOIN graph_profile_groups g USING(user_id,microcat_id,region_id)
          JOIN catalog c ON h.item_id=c.item_id AND c.microcat_id=g.microcat_id AND c.region_id=g.region_id
          GROUP BY 1,2,3,4
        ) SELECT * FROM pairs WHERE strength>0
        QUALIFY row_number() over(partition by user_id,microcat_id,region_id ORDER BY strength DESC,recent DESC,item_id)<= {profile_cap}
    ""","Graph: capped item profiles")
    # Prefer co-visits close in time. Use integer contributions for stable sums.
    sql("""CREATE OR REPLACE TABLE graph_candidates AS
        WITH edges AS (
          SELECT a.anchor_item_id,p.item_id,
              sum(CAST(a.strength::DOUBLE*p.strength*power(2,-abs(a.recent::DOUBLE-p.recent)/259200000000.0) AS HUGEINT)) AS strength,
              count(*) support
          FROM graph_anchor_users a JOIN graph_profiles p USING(user_id,microcat_id,region_id)
          WHERE a.anchor_item_id<>p.item_id GROUP BY 1,2
        ), norm AS (
          SELECT e.anchor_item_id,e.item_id,
                e.strength::DOUBLE/sqrt(1+c.pop) AS score
          FROM edges e JOIN item_pop c USING(item_id)
          WHERE e.strength>0
        ) SELECT *,row_number() over(partition by anchor_item_id ORDER BY score DESC,item_id) AS rank
        FROM norm QUALIFY rank<=120
    ""","Graph: weighted co-visitation top120")
    n=con.execute("SELECT count(*) FROM graph_candidates").fetchone()[0]
    print(f"Graph: {n:,} edges, anchor user cap {user_cap}, profile cap {profile_cap}",flush=True)

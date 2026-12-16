"""Directional, weighted item-to-item candidate retrieval on a common historical cutoff."""

import time


def compute_graph(
    con,
    catalog_path=None,
    history_path=None,
    req_table="req",
    output_table="graph_candidates",
    user_cap=48,
    profile_cap=48,
):
    if min(user_cap, profile_cap) < 1:
        raise ValueError("Invalid graph caps")
    cutoff = con.execute("SELECT max(event_time_offset_us) FROM history").fetchone()[0] or 0

    def sql(s, label):
        t = time.monotonic()
        print(time.strftime("%H:%M:%S"), label, flush=True)
        con.execute(s)
        print(time.strftime("%H:%M:%S"), f"{label}: {time.monotonic()-t:.1f}s", flush=True)

    weight = f"""CAST(1000*(CASE h.event_type WHEN 'first_text_message' THEN 3.0 WHEN 'favorite' THEN 1.8 ELSE 1.0 END)*power(2,(h.event_time_offset_us::DOUBLE-({float(cutoff)}))/604800000000.0) AS BIGINT)"""
    sql(
        f"""CREATE OR REPLACE TABLE graph_anchor_users AS
        WITH pairs AS (
          SELECT a.item_id AS anchor_item_id,h.user_id,a.microcat_id,a.region_id,
            max({weight}) strength,max(h.event_time_offset_us) recent,
            max(h.event_time_offset_us) FILTER (WHERE h.event_type='view') last_view
          FROM history h JOIN anchor_meta a USING(item_id)
          GROUP BY 1,2,3,4
        ) SELECT * FROM pairs WHERE strength>0
        QUALIFY row_number() over(partition by anchor_item_id ORDER BY strength DESC,recent DESC,user_id)<= {user_cap}
    """,
        "Graph: capped anchor users",
    )
    sql(
        """CREATE OR REPLACE TABLE graph_profile_groups AS SELECT DISTINCT user_id,microcat_id,region_id FROM graph_anchor_users""",
        "Graph: user profiles needed",
    )
    sql(
        f"""CREATE OR REPLACE TABLE graph_profiles AS
        WITH pairs AS (
          SELECT h.user_id,h.item_id,g.microcat_id,g.region_id,
          max({weight}) strength,max(h.event_time_offset_us) recent,
          max(h.event_time_offset_us) FILTER (WHERE h.event_type='first_text_message') last_msg
          FROM history h JOIN graph_profile_groups g USING(user_id,microcat_id,region_id)
          JOIN catalog c ON h.item_id=c.item_id AND c.microcat_id=g.microcat_id AND c.region_id=g.region_id
          GROUP BY 1,2,3,4
        ) SELECT * FROM pairs WHERE strength>0
        QUALIFY row_number() over(partition by user_id,microcat_id,region_id ORDER BY strength DESC,recent DESC,item_id)<= {profile_cap}
    """,
        "Graph: capped profiles and contact events",
    )
    sql(
        """CREATE OR REPLACE TABLE graph_candidates AS
        WITH edges AS (
          SELECT a.anchor_item_id,p.item_id,
              sum(CAST(a.strength::DOUBLE*p.strength*power(2,-abs(a.recent::DOUBLE-p.recent)/259200000000.0) AS HUGEINT)) AS strength,
              count(*) support,
              count(*) FILTER(WHERE p.last_msg IS NOT NULL) contact_support,
              count(*) FILTER(WHERE p.last_msg>=coalesce(a.last_view,a.recent) AND p.last_msg::DOUBLE-coalesce(a.last_view,a.recent)<=86400000000.0) forward_support,
              sum(CASE WHEN p.last_msg>=coalesce(a.last_view,a.recent) AND p.last_msg::DOUBLE-coalesce(a.last_view,a.recent)<=86400000000.0
                THEN CAST(a.strength::DOUBLE*p.strength*power(2,-(p.last_msg::DOUBLE-coalesce(a.last_view,a.recent))/86400000000.0) AS HUGEINT) ELSE 0 END) AS forward_strength
          FROM graph_anchor_users a JOIN graph_profiles p USING(user_id,microcat_id,region_id)
          WHERE a.anchor_item_id<>p.item_id GROUP BY 1,2
        ), norm AS (
          SELECT e.anchor_item_id,e.item_id,
                (e.strength::DOUBLE+1.5*e.forward_strength::DOUBLE)/sqrt(1+c.pop) AS score,
                e.support,e.contact_support,e.forward_support,e.strength::DOUBLE AS co_strength,e.forward_strength::DOUBLE AS forward_strength
          FROM edges e JOIN item_pop c USING(item_id)
          WHERE e.strength>0
        ) SELECT *,row_number() over(partition by anchor_item_id ORDER BY score DESC,item_id) AS rank
        FROM norm QUALIFY rank<=200
    """,
        "Graph: directional co-visitation top200",
    )
    print(
        f"Graph: {con.execute('SELECT count(*) FROM graph_candidates').fetchone()[0]:,} edges, anchor user cap {user_cap}, profile cap {profile_cap}",
        flush=True,
    )

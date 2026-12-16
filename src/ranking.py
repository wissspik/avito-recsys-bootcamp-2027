"""Ranking features and deterministic groupwise CatBoost."""

from __future__ import annotations
import numpy as np
import pandas as pd

BASE = ["pop", "local", "personal", "graph_signal"]
EXTRA = [
    "item_views",
    "item_favorites",
    "item_messages",
    "item_recent_views",
    "item_recent_messages",
    "item_message_share",
    "item_favorite_share",
    "item_view_trend",
    "item_age",
    "full_personal",
    "user_item_views",
    "user_item_favorites",
    "user_item_age",
    "user_item_fav_age",
    "user_group_views",
    "user_group_favorites",
    "user_group_distinct",
    "anchor_age",
    "anchor_pop",
    "anchor_views",
    "user_anchor_gap",
    "graph_score",
    "graph_support",
    "graph_contact_support",
    "graph_forward_support",
    "graph_forward_strength",
    "multi_signal",
    "multi_total",
    "multi_support",
]


def mixed(frame, location_weight, personal_weight, graph_weight):
    return (
        frame["pop"]
        + location_weight * frame["local"]
        + personal_weight * frame["personal"]
        + graph_weight * frame["graph_signal"]
    )


def top_pool(frame, config, k=200):
    if frame.empty:
        return frame.copy()
    return (
        frame.assign(_mixed=mixed(frame, *config))
        .sort_values(["request_id", "_mixed", "item_id"], ascending=[True, False, True])
        .groupby("request_id", sort=False, observed=True)
        .head(k)
        .drop(columns="_mixed")
        .reset_index(drop=True)
    )


def features(frame, *config):
    x = frame[BASE + EXTRA].astype("float32").copy()
    req = frame.request_id
    for field in (
        "pop",
        "personal",
        "graph_signal",
        "full_personal",
        "graph_score",
        "graph_forward_support",
        "item_message_share",
    ):
        v = frame[field].fillna(0)
        mx = v.groupby(req, sort=False, observed=True).transform("max").clip(lower=1e-8)
        x[field + "_relative"] = (v / mx).astype("float32")
        x[field + "_rank"] = np.log1p(
            v.groupby(req, sort=False, observed=True).rank(method="min", ascending=False)
        ).astype("float32")
    x["graph_present"] = (frame.graph_signal > 0).astype("float32")
    x["previously_seen"] = (frame.user_item_views > 0).astype("float32")
    x["previously_favorite"] = (frame.user_item_favorites > 0).astype("float32")
    x["graph_personal"] = (frame.graph_signal * frame.full_personal).astype("float32")
    x["personal_local"] = (frame.full_personal * frame.local).astype("float32")
    x["mixed_score"] = mixed(frame, *config).astype("float32")
    x["item_anchor_pop_gap"] = (frame["pop"] - frame["anchor_pop"]).astype("float32")
    x["candidate_count"] = np.log1p(
        frame.item_id.groupby(req, sort=False, observed=True).transform("size")
    ).astype("float32")
    return x


def labels(frame, truth):
    return np.fromiter(
        (int(i) in truth.get(str(r), ()) for r, i in zip(frame.request_id, frame.item_id)),
        dtype=np.int8,
        count=len(frame),
    )


def fit_ranker(frame, truth, config, params):
    from catboost import CatBoostRanker

    frame = frame.sort_values(["request_id", "item_id"]).reset_index(drop=True)
    y = labels(frame, truth)
    g, _ = pd.factorize(frame.request_id, sort=False)
    if not len(g):
        return None
    size = np.bincount(g)
    pos = np.bincount(g, weights=y)
    keep = ((pos > 0) & (pos < size))[g]
    if not keep.any():
        return None
    # Keep whole groups (including negative candidates), then calculate relative features.
    frame = frame.loc[keep].reset_index(drop=True)
    y = y[keep]
    g = g[keep]
    x = features(frame, *config)
    pr = dict(params)
    loss = pr.pop("loss_function", "PairLogit")
    print(
        f"Learning {len(frame):,} rows / {len(set(g)):,} groups, {x.shape[1]} features, {loss}",
        flush=True,
    )
    model = CatBoostRanker(
        loss_function=loss,
        task_type="CPU",
        thread_count=4,
        random_seed=42,
        bootstrap_type="No",
        random_strength=0,
        allow_writing_files=False,
        verbose=False,
        **pr,
    )
    model.fit(x, y, group_id=g)
    return model


def load_ranker(path):
    from catboost import CatBoostRanker

    m = CatBoostRanker()
    m.load_model(str(path))
    return m


def rank_order(model, frame, config):
    if frame.empty:
        return frame.copy()
    if model is None:
        return top_pool(frame, config, k=200)
    score = np.asarray(model.predict(features(frame, *config)))
    return (
        frame.assign(_prediction=score, _fusion=mixed(frame, *config))
        .sort_values(
            ["request_id", "_prediction", "_fusion", "item_id"],
            ascending=[True, False, False, True],
        )
        .drop(columns=["_prediction", "_fusion"])
        .reset_index(drop=True)
    )


def rank_pool(model, frame, location_weight, personal_weight, graph_weight):
    if frame.empty:
        return pd.DataFrame(
            {
                "request_id": pd.Series(dtype="str"),
                "item_id": pd.Series(dtype="int64"),
                "pos": pd.Series(dtype="int64"),
            }
        )
    ranked = rank_order(model, frame, (location_weight, personal_weight, graph_weight))
    ranked["pos"] = ranked.groupby("request_id", sort=False, observed=True).cumcount() + 1
    return ranked.loc[ranked.pos <= 10, ["request_id", "item_id", "pos"]].copy()


def evaluate(frame, truth):
    if not truth:
        return {"ndcg@10": None, "recall@100": None, "recall@200": None, "queries": 0}
    d = 1 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(d)
    ndcg = r100 = r200 = 0.0
    hitq = 0
    for rid, g in frame.groupby("request_id", sort=False, observed=True):
        target = truth.get(str(rid), ())
        if not target:
            continue
        rel = np.fromiter((int(i) in target for i in g.item_id.iloc[:200]), dtype=np.int8)
        n = min(len(rel), 10)
        ndcg += float(rel[:n] @ d[:n]) / float(ideal[min(10, len(target)) - 1])
        r100 += int(rel[:100].sum()) / len(target)
        r200 += int(rel.sum()) / len(target)
        hitq += int(rel.any())
    n = len(truth)
    return {
        "ndcg@10": ndcg / n,
        "recall@100": r100 / n,
        "recall@200": r200 / n,
        "queries": n,
        "hit_queries@200": hitq,
    }

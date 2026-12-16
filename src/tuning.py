"""Tune candidate blending and CatBoost against chronological validation windows."""

import argparse, gc, json, time
from pathlib import Path
import pandas as pd
import numpy as np
from ranking import top_pool, evaluate, fit_ranker, rank_order, BASE

GRID = [
    (0, 5, 15),
    (1.2, 2.2, 15),
    (0.4, 4, 10),
    (0, 3, 10),
    (0, 3, 20),
    (0, 3, 30),
    (0, 5, 10),
    (0, 5, 20),
    (0, 5, 30),
    (0, 8, 10),
    (0, 8, 20),
    (0, 8, 30),
    (0.6, 3, 10),
    (0.6, 3, 20),
    (0.6, 3, 30),
    (0.6, 5, 10),
    (0.6, 5, 20),
    (0.6, 5, 30),
    (1.2, 8, 10),
    (1.2, 8, 20),
    (1.2, 8, 30),
    (0, 10, 20),
    (0, 10, 40),
    (1.2, 2.2, 0),
]
MODEL_GRID = [
    {
        "iterations": 150,
        "depth": 5,
        "learning_rate": 0.1,
        "l2_leaf_reg": 10.0,
        "loss_function": "PairLogit",
    },
    {
        "iterations": 200,
        "depth": 6,
        "learning_rate": 0.075,
        "l2_leaf_reg": 10.0,
        "loss_function": "PairLogit",
    },
    {
        "iterations": 240,
        "depth": 7,
        "learning_rate": 0.06,
        "l2_leaf_reg": 15.0,
        "loss_function": "PairLogit",
    },
    {
        "iterations": 160,
        "depth": 6,
        "learning_rate": 0.08,
        "l2_leaf_reg": 10.0,
        "loss_function": "YetiRank:mode=NDCG;top=10",
    },
]


def load(root, days):
    folder = root / f"day{days}"
    files = sorted((folder / "pool").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No candidate pool for {folder}")
    x = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    t = pd.read_parquet(folder / "truth.parquet")
    truth = {str(k): set(map(int, v)) for k, v in t.groupby("request_id", sort=False)["item_id"]}
    print(f"day {days}: {len(x):,} candidate rows, {len(truth):,} positive queries", flush=True)
    return x, truth


def combine(folds):
    frames = []
    truth = {}
    for x, t in folds:
        frames.append(x)
        truth.update(t)
    return pd.concat(frames, ignore_index=True), truth


def metrics_with_retrieval(ranking, truth, retrieval):
    res = evaluate(ranking, truth)
    r = evaluate(retrieval, truth)
    res["reranked_recall@100"] = res["recall@100"]
    res["recall@100"] = r["recall@100"]
    res["recall@200"] = r["recall@200"]
    return res


def ceiling(frame, truth):
    d = np.cumsum(1 / np.log2(np.arange(2, 12)))
    rec = oracle = 0.0
    for rid, g in frame.groupby("request_id", sort=False, observed=True):
        target = truth.get(str(rid), ())
        if not target:
            continue
        found = len(set(map(int, g.item_id)) & target)
        rec += found / len(target)
        if found:
            oracle += d[min(found, 10) - 1] / d[min(len(target), 10) - 1]
    return {"recall": rec / len(truth), "oracle_ndcg@10": oracle / len(truth)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--validation-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fusion-trials", type=int, default=24)
    p.add_argument("--ranker-trials", type=int, default=4)
    p.add_argument("--budget", type=int, default=200)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not 1 <= a.fusion_trials <= len(GRID) or not 1 <= a.ranker_trials <= len(MODEL_GRID):
        p.error("Invalid trial counts")
    tune, tune_truth = load(a.validation_root, 2)
    thin = tune[["request_id", "item_id"] + BASE].copy()
    results = []
    best = None
    retrieval_conf = None
    for conf in GRID[: a.fusion_trials]:
        pred = top_pool(thin, conf, k=a.budget)
        met = evaluate(pred, tune_truth)
        results.append({"config": conf, **met})
        print("Fusion trial", conf, met, flush=True)
        criterion = (met["recall@200"], met["ndcg@10"])
        if best is None or criterion > best:
            best = criterion
            retrieval_conf = conf
    del thin
    gc.collect()
    best_fusion = max(results, key=lambda r: (r["ndcg@10"], r["recall@100"]))
    fusion_conf = tuple(best_fusion["config"])
    tune200 = top_pool(tune, retrieval_conf, k=a.budget)
    tune_fusion = top_pool(tune, fusion_conf, k=a.budget)
    del tune
    gc.collect()
    train_folds = []
    for day in (4, 3):
        x, t = load(a.validation_root, day)
        train_folds.append((top_pool(x, retrieval_conf, k=a.budget), t))
        del x
        gc.collect()
    x, t = combine(train_folds)
    best_ndcg = best_fusion["ndcg@10"]
    chosen_model = None
    ranker_results = []
    for params in MODEL_GRID[: a.ranker_trials]:
        try:
            tt = time.monotonic()
            m = fit_ranker(x, t, retrieval_conf, params)
            if m is None:
                break
            met = metrics_with_retrieval(
                rank_order(m, tune200, retrieval_conf), tune_truth, tune200
            )
            ranker_results.append({"params": params, "seconds": time.monotonic() - tt, **met})
            print("Ranker trial", params, met, flush=True)
            if met["ndcg@10"] > best_ndcg:
                best_ndcg = met["ndcg@10"]
                chosen_model = dict(params)
            del m
            gc.collect()
        except Exception as exc:
            print("Ranker trial failed", params, str(exc), flush=True)
            ranker_results.append({"params": params, "error": str(exc)[:300]})
    del x, t
    gc.collect()
    chosen = retrieval_conf if chosen_model else fusion_conf
    hold, hold_truth = load(a.validation_root, 1)
    full_ceiling = ceiling(hold, hold_truth)
    hold200 = top_pool(hold, chosen, k=a.budget)
    pool_ceiling = ceiling(hold200, hold_truth)
    del hold
    gc.collect()
    hold_fusion = evaluate(hold200, hold_truth)
    importance = []
    if chosen_model:
        x, t = combine(train_folds + [(tune200, tune_truth)])
        m = fit_ranker(x, t, chosen, chosen_model)
        del x, t
        gc.collect()
        m.save_model(str(a.out / "holdout_ranker.cbm"))
        hold_selected = metrics_with_retrieval(rank_order(m, hold200, chosen), hold_truth, hold200)
        del m
        gc.collect()
        x, t = combine(train_folds + [(tune200, tune_truth), (hold200, hold_truth)])
        final = fit_ranker(x, t, chosen, chosen_model)
        final.save_model(str(a.out / "ranker.cbm"))
        try:
            importance = sorted(
                [
                    {"feature": n, "importance": float(v)}
                    for n, v in zip(
                        final.feature_names_,
                        final.get_feature_importance(type="PredictionValuesChange"),
                    )
                ],
                key=lambda z: -z["importance"],
            )
        except Exception as exc:
            print("Feature importance unavailable", str(exc), flush=True)
    else:
        hold_selected = hold_fusion
    result = dict(
        selected_config=dict(
            location_weight=chosen[0], personal_weight=chosen[1], graph_weight=chosen[2]
        ),
        candidate_budget=a.budget,
        graph_user_cap=48,
        graph_profile_cap=48,
        group_top=160,
        loc_top=80,
        personal_top=80,
        fusion_trials=results,
        ranker_trials=ranker_results,
        ranker_params=chosen_model,
        selected_backend="catboost" if chosen_model else "fusion",
        tune_best_fusion=best_fusion,
        ranker_retrieval_config=retrieval_conf,
        holdout_fusion=hold_fusion,
        holdout_selected=hold_selected,
        holdout_full_pool_ceiling=full_ceiling,
        holdout_top200_ceiling=pool_ceiling,
        feature_importance=importance,
        protocol="T-96h and T-72h train; T-48h tune; T-24h holdout; positive-query conditional; current catalog proxy. Recall@100/200 is retrieval before rerank.",
    )
    result["validation_selection"] = json.loads(
        (a.validation_root / "day1" / "split.json").read_text()
    )
    (a.out / "tuning.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "Selected",
        result["selected_config"],
        result["selected_backend"],
        "holdout",
        hold_selected,
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Tune candidate fusion and a CatBoost grouped reranker using distinct chronological folds."""
import argparse, json, time
from pathlib import Path
import pandas as pd
from ranker_large import top_pool,evaluate,fit_ranker,rank_order

# (location, personal, co-visitation weight), fixed and deterministic search grid.
GRID=[
(1.2,2.2,0),(1.2,2.2,3),(0,0,3),(0.5,1.0,1.5),
(0.5,1.0,3),(0.5,1.0,6),(0.5,1.0,10),(1.2,2.2,1.5),
(1.2,2.2,6),(1.2,2.2,10),(2.0,3.5,3),(2.0,3.5,6),
(0,2.2,6),(1.2,0,6),(0,0,10),(2.0,0,3),
(0.4,4.0,6),(0.4,4.0,10),(2.0,4.0,10),(0.8,2.0,15),
(1.2,2.2,20),(0,0,20),(0.0,5.0,3),(0.0,5.0,15)
]
MODEL_GRID=[
{"iterations":90,"depth":4,"learning_rate":0.1,"l2_leaf_reg":3.0},
{"iterations":150,"depth":6,"learning_rate":0.08,"l2_leaf_reg":5.0},
{"iterations":200,"depth":7,"learning_rate":0.06,"l2_leaf_reg":8.0},
{"iterations":120,"depth":5,"learning_rate":0.1,"l2_leaf_reg":10.0},
]
def load(root,days):
    folder=root/f"day{days}"; files=sorted((folder/"pool").glob("*.parquet"))
    if not files:raise FileNotFoundError(f"No candidate pool for {folder}")
    x=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
    t=pd.read_parquet(folder/"truth.parquet")
    truth={str(k):set(map(int,v)) for k,v in t.groupby("request_id",sort=False)["item_id"]}
    print(f"day {days}: {len(x):,} candidate rows, {len(truth):,} positive queries",flush=True)
    return x,truth
def combine(folds):
    frames=[]; truth={}
    for x,t in folds:frames.append(x);truth.update(t)
    return pd.concat(frames,ignore_index=True),truth
def main():
    p=argparse.ArgumentParser();p.add_argument("--validation-root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fusion-trials",type=int,default=24);p.add_argument("--ranker-trials",type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 1<=a.fusion_trials<=len(GRID) or not 0<=a.ranker_trials<=len(MODEL_GRID):p.error("Invalid trial counts")
    train,train_truth=load(a.validation_root,3);tune,tune_truth=load(a.validation_root,2);hold,hold_truth=load(a.validation_root,1)
    results=[];best=None;chosen=None
    for conf in GRID[:a.fusion_trials]:
        pred=top_pool(tune,conf);metrics=evaluate(pred,tune_truth)
        results.append({"config":conf,**metrics})
        print("Fusion trial",conf,metrics,flush=True)
        criterion=(metrics["recall@100"],metrics["ndcg@10"])
        if best is None or criterion>best:best=criterion;chosen=conf
    retrieval_config=chosen
    best_fusion=max(results,key=lambda r:(r["ndcg@10"],r["recall@100"]))
    fusion_config=tuple(best_fusion["config"])
    train100=top_pool(train,retrieval_config);tune100=top_pool(tune,retrieval_config)
    baseline_tune=evaluate(tune100,tune_truth);best_ndcg=best_fusion["ndcg@10"];chosen_model=None;ranker_results=[]
    for params in MODEL_GRID[:a.ranker_trials]:
        t=time.monotonic();model=fit_ranker(train100,train_truth,retrieval_config,params)
        if model is None:break
        metrics=evaluate(rank_order(model,tune100,retrieval_config),tune_truth)
        ranker_results.append({"params":params,"seconds":time.monotonic()-t,**metrics})
        print("Ranker trial",params,metrics,flush=True)
        if metrics["ndcg@10"]>best_ndcg:best_ndcg=metrics["ndcg@10"];chosen_model=params
        del model
    chosen=retrieval_config if chosen_model else fusion_config
    hold100=top_pool(hold,chosen)
    hold_fusion=evaluate(hold100,hold_truth)
    hold_default=evaluate(top_pool(hold,(1.2,2.2,0)),hold_truth)
    hold_initial_graph=evaluate(top_pool(hold,(1.2,2.2,3)),hold_truth)
    if chosen_model:
        x,t=combine([(train100,train_truth),(tune100,tune_truth)])
        m=fit_ranker(x,t,chosen,chosen_model)
        hold_selected=evaluate(rank_order(m,hold100,chosen),hold_truth)
        # Honest holdout already measured; include this window in final refit.
        x,t=combine([(train100,train_truth),(tune100,tune_truth),(hold100,hold_truth)])
        final=fit_ranker(x,t,chosen,chosen_model)
        final.save_model(str(a.out/"ranker.cbm"))
    else:hold_selected=hold_fusion
    result=dict(selected_config=dict(location_weight=chosen[0],personal_weight=chosen[1],graph_weight=chosen[2]),
            fusion_trials=results,ranker_trials=ranker_results,ranker_params=chosen_model,selected_backend="catboost" if chosen_model else "fusion",
            tune_retrieval_fusion=baseline_tune,tune_best_fusion=best_fusion,ranker_retrieval_config=retrieval_config,holdout_fusion=hold_fusion,holdout_selected=hold_selected,holdout_default=hold_default,holdout_initial_graph=hold_initial_graph,
            protocol="T-72h train, T-48h tune, T-24h heldout; positive query conditional; shared active catalog proxy.")
    (a.out/"tuning.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Selected",result["selected_config"],result["selected_backend"],"holdout",hold_selected,flush=True)
if __name__=="__main__":main()

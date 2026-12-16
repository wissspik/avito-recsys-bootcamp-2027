"""Reproduce the full results from supplied parquet data, on Windows or Linux."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def run(script,*args):
    cmd=[sys.executable,"-B","-u",str(ROOT/script),*map(str,args)]
    print("RUN",subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tuning-dir",type=Path,help="Frozen tuning.json and ranker.cbm (if selected); skip training")
    p.add_argument("--max-queries",type=int,default=3000);p.add_argument("--memory",default="4GB");p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    final_dir=a.out/"final"
    if final_dir.exists():raise FileExistsError("Choose a fresh --out directory; no existing answer is overwritten")
    if a.tuning_dir:
        tune=a.tuning_dir
    else:
        vals=a.out/"validation";tune=a.out/"tuning"
        for day in (3,2,1):
            fold=vals/f"day{day}"
            run("make_validation_large.py","--data",a.data,"--out",fold,"--days",day,"--max-queries",a.max_queries,"--memory",a.memory,"--threads",a.threads)
            cut=json.loads((fold/"split.json").read_text())["cutoff_us"]
            run("large_fast_v2.py","--data",a.data,"--out",fold/"retrieval","--main-only","--graph","--cutoff-us",cut,"--requests-file",fold/"requests.parquet","--pool-output",fold/"pool","--batch",5000,"--threads",a.threads,"--memory",a.memory)
        run("tune_large.py","--validation-root",vals,"--out",tune)
    settings=json.loads((tune/"tuning.json").read_text())
    weights=settings["selected_config"]
    args=["--data",a.data,"--out",final_dir,"--graph","--batch",5000,"--memory",a.memory,"--threads",a.threads]
    for key,value in weights.items():args += ["--"+key.replace("_","-"),value]
    if settings["selected_backend"]=="catboost":args += ["--ranker-model",tune/"ranker.cbm"]
    run("large_fast_v2.py",*args)
    run("large_validate.py","--data",a.data,"--answer",final_dir/"answer.csv","--report",final_dir/"validation_main.json","--memory",a.memory,"--threads",a.threads)
    if (a.data/"requests_extra.parquet").exists():
        run("large_validate.py","--data",a.data,"--answer",final_dir/"answer_extra.csv","--extra","--report",final_dir/"validation_extra.json","--memory",a.memory,"--threads",a.threads)
    print("Reproduced:",final_dir)
if __name__=="__main__":main()

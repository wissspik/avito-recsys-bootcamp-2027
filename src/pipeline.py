"""Train, evaluate and export recommendations from the original Parquet files."""

from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    cmd = [sys.executable, "-B", "-u", str(ROOT / script), *map(str, args)]
    print("RUN", subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--tuning-dir",
        type=Path,
        help="Local frozen model and tuning.json only; not included in public repo",
    )
    p.add_argument("--memory", default="4GB")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    final_dir = a.out / "final"
    if final_dir.exists():
        raise FileExistsError("Use a fresh --out directory")
    if a.tuning_dir:
        tune = a.tuning_dir
    else:
        vals = a.out / "validation"
        tune = a.out / "tuning"
        for day, n in ((4, 8000), (3, 8000), (2, 6000), (1, 3000)):
            fold = vals / f"day{day}"
            run(
                "temporal_split.py",
                "--data",
                a.data,
                "--out",
                fold,
                "--days",
                day,
                "--max-queries",
                n,
                "--threads",
                a.threads,
                "--memory",
                a.memory,
            )
            cut = json.loads((fold / "split.json").read_text())["cutoff_us"]
            run(
                "inference.py",
                "--data",
                a.data,
                "--out",
                fold / "retrieval",
                "--main-only",
                "--graph",
                "--cutoff-us",
                cut,
                "--requests-file",
                fold / "requests.parquet",
                "--pool-output",
                fold / "pool",
                "--batch",
                3000,
                "--threads",
                a.threads,
                "--memory",
                a.memory,
            )
        run("tuning.py", "--validation-root", vals, "--out", tune, "--budget", 200)
    settings = json.loads((tune / "tuning.json").read_text())
    weights = settings["selected_config"]
    args = [
        "--data",
        a.data,
        "--out",
        final_dir,
        "--graph",
        "--batch",
        5000,
        "--memory",
        a.memory,
        "--threads",
        a.threads,
    ]
    for key, value in weights.items():
        args += ["--" + key.replace("_", "-"), value]
    for key in (
        "candidate_budget",
        "graph_user_cap",
        "graph_profile_cap",
        "group_top",
        "loc_top",
        "personal_top",
    ):
        args += ["--" + key.replace("_", "-"), settings[key]]
    if settings["selected_backend"] == "catboost":
        args += ["--ranker-model", tune / "ranker.cbm"]
    run("inference.py", *args)
    run(
        "validate.py",
        "--data",
        a.data,
        "--answer",
        final_dir / "answer.csv",
        "--report",
        final_dir / "validation_main.json",
        "--memory",
        a.memory,
        "--threads",
        a.threads,
    )
    if (a.data / "requests_extra.parquet").exists():
        run(
            "validate.py",
            "--data",
            a.data,
            "--answer",
            final_dir / "answer_extra.csv",
            "--extra",
            "--report",
            final_dir / "validation_extra.json",
            "--memory",
            a.memory,
            "--threads",
            a.threads,
        )
    print("Reproduced:", final_dir)


if __name__ == "__main__":
    main()

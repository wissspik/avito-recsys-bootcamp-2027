"""Re-export main predictions from frozen indexes/model and verify exact CSV bytes."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    settings = json.loads((run / "tuning/tuning.json").read_text())
    metrics_path = run / "final/metrics_large.json"
    answer_path = run / "final/answer.csv"
    if list((run / "final").glob("*.partial")):
        raise RuntimeError("Finish the initial export before replaying.")
    original_metrics = metrics_path.read_bytes()
    original_answer = answer_path.read_bytes()
    old = digest(answer_path)
    cmd = [
        sys.executable,
        "-B",
        str(SRC / "inference.py"),
        "--data",
        str(args.data.resolve()),
        "--out",
        str(run / "final"),
        "--reuse",
        "--reuse-graph",
        "--graph",
        "--only-export-main",
        "--batch",
        "1000",
        "--threads",
        "2",
        "--memory",
        "3GB",
    ]
    for key, value in settings["selected_config"].items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    for key in (
        "candidate_budget",
        "graph_user_cap",
        "graph_profile_cap",
        "group_top",
        "loc_top",
        "personal_top",
    ):
        cmd += ["--" + key.replace("_", "-"), str(settings[key])]
    if settings["selected_backend"] == "catboost":
        cmd += ["--ranker-model", str(run / "tuning/ranker.cbm")]
    try:
        subprocess.run(cmd, check=True)
        new = digest(answer_path)
        if old != new:
            raise AssertionError(f"Prediction replay differs: {old} != {new}")
    finally:
        # Preserve the submitted file and initial report, even if replay fails.
        answer_path.write_bytes(original_answer)
        metrics_path.write_bytes(original_metrics)
    result = {
        "prediction_replay_sha256": new,
        "identical": True,
        "scope": "Frozen indexes/model; batch and threads changed. Not a second full training run.",
        "source_sha256": {p.name: digest(p) for p in sorted(SRC.glob("*.py"))},
    }
    (run / "final/reproducibility.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

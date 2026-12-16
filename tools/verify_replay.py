"""Re-export main predictions from frozen indexes/model and verify exact CSV bytes."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    settings = json.loads((run/'tuning/tuning.json').read_text())
    metrics = json.loads((run/'final/metrics_large.json').read_text())
    old = digest(run/'final/answer.csv')
    cmd = [sys.executable,'-B',str(SRC/'large_fast_v3.py'),
           '--data',str(args.data.resolve()),'--out',str(run/'final'),
           '--reuse','--reuse-graph','--graph','--only-export-main',
           '--batch','1000','--threads','2','--memory','3GB']
    for key,value in settings['selected_config'].items():
        cmd += ['--'+key.replace('_','-'),str(value)]
    for key in ('candidate_budget','graph_user_cap','graph_profile_cap','group_top','loc_top','personal_top'):
        cmd += ['--'+key.replace('_','-'),str(settings[key])]
    if settings['selected_backend']=='catboost':
        cmd += ['--ranker-model',str(run/'tuning/ranker.cbm')]
    subprocess.run(cmd,check=True)
    new = digest(run/'final/answer.csv')
    if old!=new:
        raise AssertionError(f'Prediction replay differs: {old} != {new}')
    # Keep both initial output records: replay itself exports only main requests.
    (run/'final/metrics_large.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    result = {'prediction_replay_sha256':new,'identical':True,
              'scope':'Frozen indexes/model; batch and threads changed. Not a second full training run.',
              'source_sha256':{p.name:digest(p) for p in sorted(SRC.glob('*.py'))}}
    (run/'final/reproducibility.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

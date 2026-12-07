#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
R="$PWD/research/navsim_qd_reproduction"
M="$PWD/research/current_bev_reward"
O="$PWD/outputs/navsim_qd_reproduction"
N="$PWD/outputs/navsim_oracle"
source_train="$PWD/outputs/navsim_rm_10000"
source_test="$PWD/outputs/navsim_navtest_current_bev"
train="$PWD/outputs/navsim_qd_reproduction_train"
test_set="$PWD/outputs/navsim_qd_reproduction_gt_navtest"
py=/home/fractal/miniconda3/envs/qwen-drive/bin/python
export PYTHONPATH="$N/python_deps:$N/navsim-v1.1:$N:$R:$M:$PWD/scripts:$PWD/src:$PWD/research/anchored_flow/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$O/mpl"
report="$O/baseline_results.json"
"$py" - "$report" <<'PY'
import json,sys
from pathlib import Path
baseline=json.loads(Path(sys.argv[1]).read_text())
assert baseline["windows"]==12146 and round(baseline["baseline"]["score"],3)==90.540
PY
mkdir -p "$train" "$test_set"
sha256sum --check "$PWD/outputs/navsim_rm_3000/frozen_artifacts.sha256"
for name in cohort_index.json cohort_cache; do
    ln -sfn "$source_train/$name" "$train/$name"
    ln -sfn "$source_test/$name" "$test_set/$name"
done
ln -sfn "$source_train/gt_bev" "$train/gt_bev"
ln -sfn "$PWD/outputs/navsim_rm_final_navtest/gt_bev" "$test_set/gt_bev"
ln -sfn "$O/full_scenes.jsonl" "$test_set/cohort_scenes.jsonl"
for i in 0 1; do ln -sfn "$O/baseline_$i.jsonl" "$test_set/baseline_$i.jsonl"; done
"$py" "$R/run_train_planning.py" --source "$source_train" --output "$train" >> "$train/planning.log" 2>&1
"$py" "$M/pool_cache.py" "$train" --workers 16 >> "$train/score.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$py" "$M/train_scale.py" "$train" --mode trajectory --mode gt >> "$train/train.log" 2>&1
"$py" - "$train" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
r={mode:json.loads((p/mode/"results.json").read_text()) for mode in ("trajectory","gt")}
(p/"LOCKED.json").write_text(json.dumps(r,indent=2,allow_nan=False))
PY
"$py" "$M/pool_cache.py" "$test_set" --workers 16 >> "$test_set/score.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$py" "$M/eval_scale.py" "$train" "$test_set" "$test_set/results.json" --navtest \
    --mode trajectory --mode gt --reproduced-baseline "$report" >> "$test_set/eval.log" 2>&1

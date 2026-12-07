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
while [[ ! -s "$report" ]]; do sleep 15; done
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["numerical_reproduction_passed"])' "$report"; then
    echo "Baseline missed the locked 90.7 rounding gate. GT BEV ablation not started."
    exit 0
fi
mkdir -p "$train" "$test_set"
sha256sum --check "$PWD/outputs/navsim_rm_3000/frozen_artifacts.sha256"
for name in cohort_index.json cohort_cache; do
    ln -sfn "$source_train/$name" "$train/$name"
    ln -sfn "$source_test/$name" "$test_set/$name"
done
ln -sfn "$source_train/gt_bev" "$train/gt_bev"
ln -sfn "$PWD/outputs/navsim_rm_final_navtest/gt_bev" "$test_set/gt_bev"
for i in 0 1; do ln -sfn "$O/baseline_$i.jsonl" "$test_set/baseline_$i.jsonl"; done
"$py" "$R/fetch_nuplan.py" --cohort "$source_train/cohort.json" --output "$train/nuplan" \
    --splits mini val train_boston train_pittsburgh train_singapore train_vegas_1 train_vegas_2 train_vegas_3 train_vegas_4 train_vegas_5 train_vegas_6 test > "$train/fetch.log" 2>&1
"$py" "$R/prepare_scenes.py" --source "$source_train" --nuplan "$train/nuplan" \
    --demo "$PWD/data/demo/planning_scenes.jsonl" --output "$train/cohort_scenes.jsonl" > "$train/prepare.log" 2>&1
"$py" "$R/prepare_scenes.py" --source "$source_test" --nuplan "$O/nuplan_test" \
    --demo "$PWD/data/demo/planning_scenes.jsonl" --output "$test_set/cohort_scenes.jsonl" > "$test_set/prepare.log" 2>&1
pids=()
for i in 0 1; do
    CUDA_VISIBLE_DEVICES="$i" "$py" scripts/run_planning.py --model Qwen-Drive-1.0-4B \
        --planner Qwen-Drive-1.0-4B/planner-rl --scenes "$train/cohort_scenes.jsonl" --image-root "$source_train/sensors" \
        --mode reasoning_planning --num-workers 2 --num-samples 1 --seed 42 --num-shards 2 --shard-index "$i" \
        --output "$train/baseline_$i.jsonl" > "$train/planner_$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" "$M/pool_cache.py" "$train" --workers 16 > "$train/score.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$py" "$M/train_scale.py" "$train" --mode trajectory --mode gt > "$train/train.log" 2>&1
"$py" - "$train" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
r={mode:json.loads((p/mode/"results.json").read_text()) for mode in ("trajectory","gt")}
(p/"LOCKED.json").write_text(json.dumps(r,indent=2,allow_nan=False))
PY
"$py" "$M/pool_cache.py" "$test_set" --workers 16 > "$test_set/score.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$py" "$M/eval_scale.py" "$train" "$test_set" "$test_set/results.json" --navtest \
    --mode trajectory --mode gt --reproduced-baseline "$report" > "$test_set/eval.log" 2>&1

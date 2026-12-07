#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
R="$PWD/research/current_bev_reward"
E="$PWD/outputs/navsim_rm_10000"
S="$PWD/outputs/navsim_rm_3000"
O="$PWD/outputs/navsim_oracle"
qd=/home/fractal/miniconda3/envs/qwen-drive
export PYTHONPATH="$O/python_deps:$O/navsim-v1.1:$O:$R:$PWD/scripts:$PWD/src:$PWD/research/anchored_flow/src"
export NUPLAN_MAPS_ROOT="$O/maps/nuplan-maps-v1.0" MPLCONFIGDIR="$E/mpl"
export PATH="$qd/bin:$PATH" CUDA_HOME="$qd" TORCH_EXTENSIONS_DIR="$O/torch_extensions" MAX_JOBS=2
export CC="$qd/bin/x86_64-conda-linux-gnu-gcc" CXX="$qd/bin/x86_64-conda-linux-gnu-g++"
export CPLUS_INCLUDE_PATH="$qd/targets/x86_64-linux/include"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$qd/bin/python"
mkdir -p "$E" "$E/sensors" "$E/qd_latents"
sha256sum --check "$S/frozen_artifacts.sha256"
while [[ ! -s "$E/cohort.json" ]]; do sleep 8; done
ln -sfn ../navsim_oracle/maps "$E/maps"
for file in fetch_indexed_cohort.py prepare_cohort.py export_qd_latents.py; do
    cp "$S/$file" "$E/$file"
done
if [[ ! -s "$E/cohort_index.json" || ! -s "$E/cohort_scenes.jsonl" ]]; then
    "$py" "$R/seed_train_scale.py" "$E" "$S" "$O" "$PWD/outputs/navsim_rm_expanded_eval" > "$E/reuse.log" 2>&1
    "$py" "$E/fetch_indexed_cohort.py" > "$E/fetch.log" 2>&1 &
    fetch=$!
    cache_pids=()
    for i in {0..15}; do
        "$py" "$E/prepare_cohort.py" --cache-only --partitions 16 --partition "$i" > "$E/cache_$i.log" 2>&1 &
        cache_pids+=("$!")
    done
    for pid in "${cache_pids[@]}"; do wait "$pid"; done
    wait "$fetch"
    "$py" "$E/prepare_cohort.py" > "$E/prepare.log" 2>&1
fi
"$py" - "$E" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
idx=json.loads((p/"cohort_index.json").read_text())
assert len(idx)==10000
assert not json.loads((p/"indexed_cohort_missing.json").read_text())
PY
"$py" "$R/gt_bev_cache.py" "$E" --workers 10 > "$E/gt.log" 2>&1 &
gt=$!
common=(--model Qwen-Drive-1.0-4B --planner Qwen-Drive-1.0-4B/planner-rl --scenes "$E/cohort_scenes.jsonl"
        --image-root "$E/sensors" --mode reasoning_planning --num-workers 2 --attn-implementation sdpa
        --num-samples 1 --seed 42 --num-shards 2)
for i in 0 1; do
    (
      if [[ ! -f "$E/planner_$i.ready" ]]; then
          CUDA_VISIBLE_DEVICES="$i" "$py" scripts/run_planning.py "${common[@]}" --shard-index "$i" --output "$E/baseline_$i.jsonl" >> "$E/planner_$i.log" 2>&1
          touch "$E/planner_$i.ready"
      fi
      CUDA_VISIBLE_DEVICES="$i" "$py" "$E/export_qd_latents.py" --partitions 2 --partition "$i" >> "$E/bev_$i.log" 2>&1
    ) &
    gpu_pids[$i]=$!
done
while [[ ! -f "$E/planner_0.ready" || ! -f "$E/planner_1.ready" ]]; do
    for pid in "${gpu_pids[@]}"; do if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi; done
    sleep 5
done
"$py" "$R/pool_cache.py" "$E" --reuse "$S" --workers 12 > "$E/score.log" 2>&1 &
score=$!
wait "$gt"
wait "$score"
for pid in "${gpu_pids[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES=0 "$py" "$R/train_scale.py" "$E" > "$E/train.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$py" "$R/eval_scale.py" "$E" "$PWD/outputs/navsim_rm_expanded_eval" "$E/independent_eval.json" --old "$PWD/outputs/navsim_cross_attention_reward" > "$E/independent_eval.log" 2>&1
T="$PWD/outputs/navsim_rm_final_navtest"
C="$PWD/outputs/navsim_navtest_current_bev"
mkdir -p "$T"
for name in baseline_0.jsonl baseline_1.jsonl cohort_cache cohort_index.json cohort_metadata cohort_scenes.jsonl qd_latents; do
    ln -sfn "$C/$name" "$T/$name"
done
"$py" "$R/pool_cache.py" "$T" --workers 16 > "$T/score.log" 2>&1 &
score=$!
"$py" "$R/gt_bev_cache.py" "$T" --workers 10 > "$T/gt.log" 2>&1 &
gt=$!
wait "$score"
wait "$gt"
CUDA_VISIBLE_DEVICES=0 "$py" "$R/eval_scale.py" "$E" "$T" "$T/results.json" --navtest > "$T/eval.log" 2>&1

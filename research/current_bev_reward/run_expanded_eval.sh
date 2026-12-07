#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
R="$PWD/research/current_bev_reward"
E="$PWD/outputs/navsim_rm_expanded_eval"
S="$PWD/outputs/navsim_rm_3000"
O="$PWD/outputs/navsim_oracle"
qd=/home/fractal/miniconda3/envs/qwen-drive
export PYTHONPATH="$O/python_deps:$O/navsim-v1.1:$O:$PWD/scripts:$PWD/src:$PWD/research/anchored_flow/src"
export NUPLAN_MAPS_ROOT="$O/maps/nuplan-maps-v1.0" MPLCONFIGDIR="$E/mpl"
export PATH="$qd/bin:$PATH" CUDA_HOME="$qd" TORCH_EXTENSIONS_DIR="$O/torch_extensions" MAX_JOBS=2
export CC="$qd/bin/x86_64-conda-linux-gnu-gcc" CXX="$qd/bin/x86_64-conda-linux-gnu-g++"
export CPLUS_INCLUDE_PATH="$qd/targets/x86_64-linux/include"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$qd/bin/python"
mkdir -p "$E" "$E/sensors"
sha256sum --check "$S/frozen_artifacts.sha256"
sha256sum --check "$E/frozen_rm.sha256"
while [[ ! -s "$E/cohort.json" || ! -f "$E/cohort_timing_exclusions.json" ]]; do sleep 8; done
ln -sfn ../navsim_oracle/maps "$E/maps"
for file in fetch_indexed_cohort.py prepare_cohort.py export_qd_latents.py score_anchors.py; do
    cp "$S/$file" "$E/$file"
done
"$py" - "$E" "$O" <<'PY'
import json,sys
from pathlib import Path
out, prior = map(Path, sys.argv[1:])
cohort = json.loads((out/"cohort.json").read_text())
for row in cohort.values():
    for frame in row["frames"]:
        source = prior/"sensors"/frame
        dest = out/"sensors"/frame
        if source.is_file() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source)
PY
"$py" "$E/fetch_indexed_cohort.py" > "$E/fetch.log" 2>&1 &
fetch=$!
cache_pids=()
for i in {0..7}; do
    "$py" "$E/prepare_cohort.py" --cache-only --partitions 8 --partition "$i" > "$E/cache_$i.log" 2>&1 &
    cache_pids+=("$!")
done
for pid in "${cache_pids[@]}"; do wait "$pid"; done
wait "$fetch"
"$py" "$E/prepare_cohort.py" > "$E/prepare.log" 2>&1
"$py" - "$E" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
index=json.loads((p/"cohort_index.json").read_text())
cohort=json.loads((p/"cohort.json").read_text())
assert len(index)==sum(len(row["indices"]) for row in cohort.values())>=1000
assert not json.loads((p/"indexed_cohort_missing.json").read_text())
PY
common=(--model Qwen-Drive-1.0-4B --planner Qwen-Drive-1.0-4B/planner-rl --scenes "$E/cohort_scenes.jsonl"
        --image-root "$E/sensors" --mode reasoning_planning --num-workers 2 --attn-implementation sdpa
        --num-samples 1 --seed 42 --num-shards 2)
for i in 0 1; do
    (
      CUDA_VISIBLE_DEVICES="$i" "$py" scripts/run_planning.py "${common[@]}" --shard-index "$i" --output "$E/baseline_$i.jsonl" > "$E/planner_$i.log" 2>&1
      touch "$E/planner_$i.ready"
      CUDA_VISIBLE_DEVICES="$i" "$py" "$E/export_qd_latents.py" --partitions 2 --partition "$i" > "$E/bev_$i.log" 2>&1
    ) &
    gpu_pids[$i]=$!
done
while [[ ! -f "$E/planner_0.ready" || ! -f "$E/planner_1.ready" ]]; do
    for pid in "${gpu_pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
    done
    sleep 5
done
"$py" "$E/score_anchors.py" > "$E/score.log" 2>&1 &
score=$!
for pid in "${gpu_pids[@]}"; do wait "$pid"; done
wait "$score"
CUDA_VISIBLE_DEVICES=0 "$py" "$R/evaluate_expanded.py" --data "$E" --previous "$S" \
    --transformer "$PWD/outputs/navsim_cross_attention_reward" --loop "$PWD/outputs/navsim_loop_reward" > "$E/eval.log" 2>&1

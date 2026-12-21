#!/usr/bin/env bash
set -euo pipefail
cd /home/fractal/qwen-drive
source research/perception_guided/env.sh
QD_GUIDED_OUT="${QD_GUIDED_OUT:-outputs/perception_guided/run1}"
QD_GUIDED_COMMON=(--train-cache outputs/perception_guided/online_train --val-cache outputs/perception_guided/online_val --device cuda:0 --feature-device cuda:1 --learning-rate 1e-5 --gradient-accumulation 8 --candidates 16 --solver-steps 10 --seed 42)
"$QD_GUIDED_PY" -m qwen_drive_guided.train --stage preflight "${QD_GUIDED_COMMON[@]}" --steps 200 --output "$QD_GUIDED_OUT/preflight"
"$QD_GUIDED_PY" research/perception_guided/continue_pipeline.py --run "$QD_GUIDED_OUT"

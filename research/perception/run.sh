#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=".:src:research/perception/src:research/world_model/src:tools/waymo_e2e"
export PATH="/home/fractal/miniconda3/envs/qwen-drive/bin:$PATH"
export CC=/home/fractal/miniconda3/envs/qwen-drive/bin/x86_64-conda-linux-gnu-gcc
export CXX=/home/fractal/miniconda3/envs/qwen-drive/bin/x86_64-conda-linux-gnu-g++
export CPLUS_INCLUDE_PATH=/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/include
export LIBRARY_PATH=/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/lib
export LD_LIBRARY_PATH="/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="$PWD/outputs/world_model/runtime/torch_extensions"
export MAX_JOBS=4
module="$1"
shift
if [[ "$module" == *.* ]]; then
    python -m "$module" "$@"
else
    python -m "qwen_drive_perception_finetune.$module" "$@"
fi

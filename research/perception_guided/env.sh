#!/usr/bin/env bash
# Source from the repository root before GPU commands.
cd /home/fractal/qwen-drive
export PYTHONPATH="$PWD/src:$PWD/research/perception_guided/src"
export WAYMO_OPEN_DATASET_SRC="$PWD/third_party/waymo-open-dataset/src"
export PATH="/home/fractal/miniconda3/envs/qwen-drive/bin:$PATH"
export CC=/home/fractal/miniconda3/envs/qwen-drive/bin/x86_64-conda-linux-gnu-gcc
export CXX=/home/fractal/miniconda3/envs/qwen-drive/bin/x86_64-conda-linux-gnu-g++
export CPLUS_INCLUDE_PATH=/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/include
export LIBRARY_PATH=/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/lib
export LD_LIBRARY_PATH="/home/fractal/miniconda3/envs/qwen-drive/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="$PWD/outputs/perception_guided/runtime/torch_extensions"
export MAX_JOBS=4
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
QD_GUIDED_PY=/home/fractal/miniconda3/envs/qwen-drive/bin/python

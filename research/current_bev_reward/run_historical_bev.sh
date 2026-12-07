#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
R="$PWD/research/current_bev_reward"
O="$PWD/outputs/navsim_historical_bev"
N="$PWD/outputs/navsim_oracle"
P="$PWD/outputs/navsim_qd_reproduction_train"
V="$PWD/outputs/navsim_qd_reproduction_gt_navtest"
B="$PWD/outputs/navsim_qd_reproduction/baseline_results.json"
train_source="$PWD/outputs/navsim_rm_10000"
dev_source="$PWD/outputs/navsim_rm_expanded_eval"
test_source="$PWD/outputs/navsim_navtest_current_bev"
qd=/home/fractal/miniconda3/envs/qwen-drive
py="$qd/bin/python"
export PYTHONPATH="$N/python_deps:$N/navsim-v1.1:$N:$R:$PWD/scripts:$PWD/src:$PWD/research/anchored_flow/src"
export PATH="$qd/bin:$PATH" CUDA_HOME="$qd" TORCH_EXTENSIONS_DIR="$N/torch_extensions" MAX_JOBS=2
export CC="$qd/bin/x86_64-conda-linux-gnu-gcc" CXX="$qd/bin/x86_64-conda-linux-gnu-g++"
export CPLUS_INCLUDE_PATH="$qd/targets/x86_64-linux/include"
export MPLCONFIGDIR="$O/mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

prepare_qd() {
    local source="$1" out="$2"
    shift 2
    if [[ -s "$out/qd_dense_index.json" && -s "$out/qd_dense.npy" ]]; then return; fi
    if [[ ! -s "$out/qd_export_manifest.json" ]]; then
        "$py" "$R/prepare_qd_history.py" "$source" "$out" "$@" >> "$out/qd_prepare.log" 2>&1
    fi
    local pids=()
    for i in 0 1; do
        CUDA_VISIBLE_DEVICES="$i" "$py" "$R/export_history_qd.py" "$source" "$out" >> "$out/qd_export_$i.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    "$py" "$R/pack_history_qd.py" "$out" >> "$out/qd_pack.log" 2>&1
}

while [[ ! -s "$O/gt/current/locked.json" || ! -s "$O/gt/historical/locked.json" || ! -s "$O/dev/pool.npz" || ! -s "$O/dev/history.json" ]]; do sleep 15; done
if [[ ! -s "$O/gt_dev.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$py" "$R/eval_history.py" --data "$O/dev" --history "$O/dev" --models "$O" \
      --mode gt --train-split "$P/training_split.json" --output "$O/gt_dev.json" >> "$O/gt_dev.log" 2>&1
fi
echo "GT matched dev evaluation complete. Begin QD without a PDMS gate."
if [[ ! -s "$O/dev/qd_export_manifest.json" ]]; then
    "$py" "$R/prepare_qd_history.py" "$dev_source" "$O/dev" --workers 6 \
      --cached "$dev_source/qd_latents" "$train_source/qd_latents" >> "$O/dev/qd_prepare.log" 2>&1 &
    dev_assets=$!
fi
if [[ ! -s "$O/test/qd_export_manifest.json" && -z "${HISTORY_TEST_DOWNLOAD_PID:-}" ]]; then
    "$py" "$R/prepare_qd_history.py" "$test_source" "$O/test" --test --workers 8 \
      --cached "$test_source/qd_latents" >> "$O/test/qd_prepare.log" 2>&1 &
    test_assets=$!
fi
prepare_qd "$train_source" "$O/train" --cached "$train_source/qd_latents" "$PWD/outputs/navsim_oracle/qd_latents" "$dev_source/qd_latents"
CUDA_VISIBLE_DEVICES=0 "$py" "$R/train_history.py" --data "$P" --history "$O/train" --output "$O/qd" \
    --mode qd --init "$train_source/qd/reward.pt" >> "$O/qd_train.log" 2>&1
if [[ -n "${dev_assets:-}" ]]; then wait "$dev_assets"; fi
prepare_qd "$dev_source" "$O/dev" --cached "$dev_source/qd_latents" "$train_source/qd_latents"
if [[ ! -s "$O/qd_dev.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$py" "$R/eval_history.py" --data "$O/dev" --history "$O/dev" --models "$O" \
      --mode qd --train-split "$P/training_split.json" --output "$O/qd_dev.json" >> "$O/qd_dev.log" 2>&1
fi
sha256sum "$O"/{gt,qd}/{current,historical}/{locked.json,reward.pt} > "$O/locked-before-navtest.sha256"
echo "All four policies frozen. Start navtest input preparation and final evaluation."
"$py" "$R/prepare_history.py" "$test_source" "$O/test" >> "$O/test/gt_build.log" 2>&1 &
gt=$!
if [[ -n "${test_assets:-}" ]]; then wait "$test_assets"; fi
if [[ -n "${HISTORY_TEST_DOWNLOAD_PID:-}" ]]; then
    while [[ ! -s "$O/test/qd_export_manifest.json" ]] && kill -0 "$HISTORY_TEST_DOWNLOAD_PID" 2>/dev/null; do
        if [[ $(ps -o stat= -p "$HISTORY_TEST_DOWNLOAD_PID") == Z* ]]; then break; fi
        sleep 10
    done
fi
prepare_qd "$test_source" "$O/test" --test --cached "$test_source/qd_latents"
wait "$gt"
sha256sum --check "$O/locked-before-navtest.sha256"
CUDA_VISIBLE_DEVICES=0 "$py" "$R/eval_history.py" --data "$V" --history "$O/test" --models "$O" --mode gt --mode qd \
    --train-split "$P/training_split.json" --output "$O/navtest_results.json" --navtest-reference "$B" >> "$O/navtest_eval.log" 2>&1
sha256sum --check "$O/locked-before-navtest.sha256"

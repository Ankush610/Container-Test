#!/bin/bash
#SBATCH --job-name=vllm_bench_single
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --reservation=cdac_apps
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
#SBATCH --output=./logs/vllm_bench_%j.out
#SBATCH --error=./logs/vllm_bench_%j.err
#SBATCH --time=00:45:00
#SBATCH --signal=B:SIGTERM@60

set -euo pipefail
mkdir -p ./logs ./results

SIF=./vllm.sif
BENCH=./testing/vllm-bench
MODEL="Qwen/Qwen3.5-9B"

# Single node, all GPUs on it — tensor-parallel only, no pipeline-parallel,
# no Ray cluster needed.
TP_SIZE=2
VLLM_PORT=8000

# Persist the HF cache on shared/home storage so the 9B model isn't
# re-downloaded on every run of this demo.
HF_CACHE_DIR="$HOME/.cache/huggingface"
mkdir -p "$HF_CACHE_DIR"

echo "===================================="
echo "Job Name    : $SLURM_JOB_NAME"
echo "Node        : $(hostname)"
echo "GPUs        : $TP_SIZE"
echo "Model       : $MODEL"
echo "===================================="

# ---- always tear the server down before the job exits ----
SERVE_PID=""
cleanup() {
    echo "Cleaning up: stopping vLLM server..."
    if [[ -n "$SERVE_PID" ]]; then
        kill "$SERVE_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# ---- 1. Launch the vLLM server, backgrounded so the script continues ----
# Compute nodes have no internet access, so force offline mode: the model
# is already fully cached under HF_HOME, and without this vLLM still tries
# (and fails) to hit the HF Hub API just to list repo files.
srun --overlap --nodes=1 --ntasks=1 \
    apptainer exec --nv \
    --bind "$HF_CACHE_DIR:/model/hf-cache" --env HF_HOME=/model/hf-cache --env HF_TOKEN="$HF_TOKEN" \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    "$SIF" vllm serve "$MODEL" \
        --host 0.0.0.0 --port "$VLLM_PORT" \
        --tensor-parallel-size "$TP_SIZE" \
    > "./logs/vllm_serve_${SLURM_JOB_ID}.log" 2>&1 &
SERVE_PID=$!

# ---- 2. Wait for the server to report healthy ----
echo "Waiting for vLLM server at 127.0.0.1:${VLLM_PORT} to become healthy..."
READY=0
for i in $(seq 1 60); do
    if srun --overlap --nodes=1 --ntasks=1 \
        curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: vLLM server did not become healthy in time."
    echo "Check ./logs/vllm_serve_${SLURM_JOB_ID}.log for details."
    exit 1
fi
echo "Server is up."

# ---- 3. Quick-start benchmark: random dataset, single concurrency point ----
echo "Running vllm-bench..."
srun --overlap --nodes=1 --ntasks=1 \
    "$BENCH" \
    --backend vllm \
    --base-url "http://127.0.0.1:${VLLM_PORT}" \
    --model "$MODEL" \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 128 \
    --num-prompts 1000 \
    --max-concurrency 200 \
    --save-result --result-dir ./results

echo "Benchmark complete. Results in ./results/"
echo "Job finishing — cleanup will stop the server now."
# `cleanup` fires automatically via the EXIT trap here.

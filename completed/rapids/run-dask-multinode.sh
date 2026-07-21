#!/bin/bash
#SBATCH --job-name=rapids_dask_mnmg
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --reservation=cdac_apps
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
#SBATCH --output=./logs/logs_%j.out
#SBATCH --error=./logs/logs_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodelist=gpu[35,19]

mkdir -p ./logs ./testing/data ./testing/output

SIF=./rapids-26.06-cuda12.sif

NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
SCHED_NODE=$(echo "$NODES" | head -n1)
SCHED_ADDR="tcp://${SCHED_NODE}:8786"

echo "===================================="
echo "Job Name    : $SLURM_JOB_NAME"
echo "Nodes       : $SLURM_NNODES ($NODES)"
echo "Scheduler   : $SCHED_ADDR"
echo "===================================="

# 1) Dask scheduler on node 0 only
srun --overlap --nodes=1 --ntasks=1 -w "$SCHED_NODE" \
    apptainer exec --nv "$SIF" \
    dask scheduler --host 0.0.0.0 --port 8786 \
    --dashboard-address 0.0.0.0:8787 &
SCHED_PID=$!

echo "[run] waiting for scheduler to come up..."
sleep 15

# 2) dask-cuda-worker on every node (scheduler node included) — one worker
#    process per node, which itself spawns one CUDA worker per visible GPU.
srun --overlap --ntasks-per-node=1 \
    apptainer exec --nv \
    --bind ./testing:/code --bind ./testing/data:/data --bind ./testing/output:/output \
    --env DASK_PROTOCOL=tcp \
    "$SIF" \
    dask-cuda-worker "$SCHED_ADDR" --protocol tcp &
WORKER_PID=$!

echo "[run] waiting for workers to register..."
sleep 20

# 3) Run the training client once, from the scheduler node
srun --overlap --nodes=1 --ntasks=1 -w "$SCHED_NODE" \
    apptainer exec --nv \
    --bind ./testing:/code --bind ./testing/data:/data --bind ./testing/output:/output \
    "$SIF" \
    python /code/dask_mnmg_covtype.py \
    --scheduler "$SCHED_ADDR" \
    --epochs 10

echo "===================================="
echo "Training Completed"
echo "===================================="

# 4) Tear down the background scheduler/worker steps so the job exits cleanly
kill "$WORKER_PID" "$SCHED_PID" 2>/dev/null
wait

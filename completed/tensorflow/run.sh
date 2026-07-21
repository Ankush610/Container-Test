#!/bin/bash
#SBATCH --job-name=mnist_tf_multiworker
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1        # one process per node -- TF uses all GPUs on that node internally
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
#SBATCH --output=./logs/logs_%j.out
#SBATCH --error=./logs/logs_%j.err
#SBATCH --time=02:00:00
#SBATCH --reservation=cdac_apps
#SBATCH --nodelist=gpu[35,19]

mkdir -p ./logs

# Resolve the node list on the HOST -- the container has no `scontrol`, so
# tensorboard-mnist.py can't build TF_CONFIG itself. We hand it the resolved
# hostnames instead; the script turns these + its own $SLURM_PROCID into
# TF_CONFIG and picks MultiWorkerMirroredStrategy.
export TF_WORKER_HOSTS=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -)
export TF_WORKER_PORT=29500
export GPUS_PER_NODE=2   # informational only -- MultiWorkerMirroredStrategy auto-uses all GPUs visible to the process

echo "===================================="
echo "Job Name     : $SLURM_JOB_NAME"
echo "Worker Hosts : $TF_WORKER_HOSTS"
echo "Nodes        : $SLURM_NNODES"
echo "GPUs/Node    : $GPUS_PER_NODE"
echo "===================================="

# One task per node -- srun sets SLURM_PROCID per task (0..N-1, matching
# node order in SLURM_JOB_NODELIST), which the script uses as its TF worker
# index. SLURM_* env vars pass through into the container automatically
# (apptainer forwards the host environment unless --cleanenv is given).
srun apptainer exec --nv \
        --bind ./testing:/code \
        --pwd /code \
        tensorflow.sif \
        python -u /code/tensorboard-mnist.py \
        --epochs=10 \
        --batch-size=256 \
        --hidden=64

echo "===================================="
echo "Training Completed"
echo "===================================="

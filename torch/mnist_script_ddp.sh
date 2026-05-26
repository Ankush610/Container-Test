#!/bin/bash
#SBATCH --job-name=mnist_ddp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --partition=gpu
#SBATCH --output=logs/mnist_ddp_%j.out
#SBATCH --error=logs/mnist_ddp_%j.err

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500

echo "===================================="
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "Starting Multi-Node DDP inside Apptainer"
echo "===================================="

srun apptainer exec --nv \
    --bind /home/omjadhav/ankush/container/torch/testing:/code \
    --pwd /code \
    /home/omjadhav/ankush/container/torch/torch.sif \
    torchrun \
        --nnodes=$SLURM_NNODES \
        --nproc-per-node=2 \
        --rdzv-id=10 \
        --rdzv-backend=c10d \
        --rdzv-endpoint=$MASTER_ADDR:$MASTER_PORT \
        /code/02_mnist_code_ddp.py --epochs=10 --batch-size=32

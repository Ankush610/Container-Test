#!/bin/bash
#SBATCH --job-name=mnist_tf_ddp
#SBATCH --nodes=1                  # MirroredStrategy = single node only
#SBATCH --ntasks-per-node=1        # one python process, TF handles GPUs internally
#SBATCH --gres=gpu:2               # TF will auto-use both
#SBATCH --partition=gpu
#SBATCH --output=logs/mnist_tf_%j.out
#SBATCH --error=logs/mnist_tf_%j.err

echo "===================================="
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Starting TensorFlow MirroredStrategy inside Apptainer"
echo "===================================="

srun apptainer exec --nv \
    --bind /home/omjadhav/ankush/container/tensorflow/testing:/code \
    --pwd /code \
    /home/omjadhav/ankush/container/tensorflow/tensorflow.sif \
    python /code/02_mnist_code_ddp.py \
        --epochs=10 \
        --batch-size=256 \
        --hidden=64

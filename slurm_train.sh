#!/bin/bash
# Train the leaf model on an HPC cluster GPU node.
# Submit with:  sbatch hpc/slurm_train.sh
# NOTE: partition / gres names differ per cluster. Ask your admin or run `sinfo`.
#SBATCH --job-name=cropbot-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

uv sync
nvidia-smi
uv run python -m cropbot.vision.train data/leaves --epochs 10

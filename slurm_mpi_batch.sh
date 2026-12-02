#!/bin/bash
# Classify a large folder of field photos using MPI across GPUs/nodes.
# Submit with:  sbatch hpc/slurm_mpi_batch.sh
# NOTE: partition / gres names differ per cluster. Ask your admin or run `sinfo`.
#SBATCH --job-name=cropbot-mpi
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

uv sync --extra hpc
srun uv run python -m cropbot.hpc.mpi_batch data/field_photos results.json

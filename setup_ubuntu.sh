#!/usr/bin/env bash
# One-shot setup for Ubuntu (Server or Desktop): uv, MPI, Julia, project deps.
# Run:  bash scripts/setup_ubuntu.sh
set -euo pipefail

echo "== System packages =="
sudo apt update
sudo apt install -y git curl build-essential python3 openmpi-bin libopenmpi-dev

echo "== uv (Python package/project manager) =="
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== Julia (via juliaup) =="
curl -fsSL https://install.julialang.org | sh -s -- --yes || echo "Julia install skipped"

echo "== NVIDIA / CUDA check =="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "No NVIDIA driver found. If this machine has an NVIDIA GPU, run:"
    echo "  sudo ubuntu-drivers autoinstall && sudo reboot"
    echo "(PyTorch from uv bundles the CUDA runtime, so you only need the driver.)"
fi

echo "== Project dependencies =="
uv sync --extra hpc

echo "== Verify =="
uv run python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
mpirun --version | head -n 1 || true
echo "Done."

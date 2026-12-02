"""Classify a big folder of leaf photos in parallel with MPI.

Each MPI rank takes a slice of the images, runs the CUDA model on its own GPU
(rank % number_of_gpus), and rank 0 gathers everything into one JSON file.

    mpirun -n 4 uv run python -m cropbot.hpc.mpi_batch data/field_photos results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from mpi4py import MPI
from PIL import Image


def main() -> None:
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    folder, out_file = Path(sys.argv[1]), sys.argv[2]

    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())

    # Import after set_device so the classifier's "cuda" points at this rank's GPU.
    from cropbot.vision.classifier import load_model, predict_one

    chunks = None
    if rank == 0:
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        chunks = [paths[i::size] for i in range(size)]
    mine = comm.scatter(chunks, root=0)

    model, classes = load_model()
    results = []
    for p in mine:
        label, conf = predict_one(model, classes, Image.open(p))
        results.append({"file": p.name, "label": label, "confidence": round(conf, 4)})

    gathered = comm.gather(results, root=0)
    if rank == 0:
        flat = [r for part in gathered for r in part]
        Path(out_file).write_text(json.dumps(flat, indent=2))
        print(f"Classified {len(flat)} images with {size} MPI ranks -> {out_file}")


if __name__ == "__main__":
    main()

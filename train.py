"""Train the leaf classifier with transfer learning (uses CUDA + mixed precision).

Dataset layout (torchvision ImageFolder):
    data/leaves/<class_name>/*.jpg

Run:
    uv run python -m cropbot.vision.train data/leaves --epochs 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from cropbot.vision.classifier import DEVICE, build_model

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            NORM,
        ]
    )
    val_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])

    train_ds = datasets.ImageFolder(args.data_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(args.data_dir, transform=val_tf)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(train_ds), generator=g).tolist()
    cut = int(0.8 * len(idx))
    train_dl = DataLoader(Subset(train_ds, idx[:cut]), args.batch, shuffle=True, num_workers=4)
    val_dl = DataLoader(Subset(val_ds, idx[cut:]), args.batch, num_workers=4)

    model = build_model(len(train_ds.classes), pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    use_cuda = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "classes.json").write_text(json.dumps(train_ds.classes))
    best = 0.0

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=use_cuda):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.numel()
        acc = correct / max(total, 1)
        print(f"epoch {epoch + 1}/{args.epochs}  val_acc={acc:.3f}  device={DEVICE}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / "leaf_model.pt")

    print(f"Best val accuracy: {best:.3f}. Saved to {out}/")


if __name__ == "__main__":
    main()

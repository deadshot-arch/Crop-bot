"""Leaf-disease classifier with confirmation logic.

The bot never guesses. Rules:
  1. Every photo gets a softmax confidence (CUDA is used automatically if present).
  2. A diagnosis is CONFIRMED only if enough photos agree on the same label
     AND each of those photos is above the confidence threshold.
  3. Anything else is UNSURE -> ask for an expert check.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

# CUDA if available, else CPU. With several GPUs, call torch.cuda.set_device() first.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


@dataclass
class Diagnosis:
    status: str  # "CONFIRMED" or "UNSURE"
    label: str | None
    confidence: float
    votes: dict[str, int] = field(default_factory=dict)
    message: str = ""


def build_model(num_classes: int, pretrained: bool = False) -> torch.nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def load_model(model_dir: str | Path = "models"):
    model_dir = Path(model_dir)
    classes = json.loads((model_dir / "classes.json").read_text())
    model = build_model(len(classes))
    model.load_state_dict(torch.load(model_dir / "leaf_model.pt", map_location=DEVICE))
    return model.to(DEVICE).eval(), classes


@torch.no_grad()
def predict_one(model, classes, image: Image.Image) -> tuple[str, float]:
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0].cpu()
    conf, idx = probs.max(0)
    return classes[int(idx)], float(conf)


def confirm(
    model,
    classes,
    images: list[Image.Image],
    min_conf: float = 0.90,
    min_agree: int = 3,
) -> Diagnosis:
    """Diagnose from several photos of the same plant. Returns CONFIRMED or UNSURE."""
    if len(images) < min_agree:
        return Diagnosis("UNSURE", None, 0.0, message=f"Need at least {min_agree} photos.")

    preds = [predict_one(model, classes, im) for im in images]
    votes = Counter(label for label, conf in preds if conf >= min_conf)

    if not votes:
        best = max(c for _, c in preds)
        return Diagnosis(
            "UNSURE", None, best, message="Confidence too low. Needs an expert check."
        )

    label, n = votes.most_common(1)[0]
    if n < min_agree:
        return Diagnosis(
            "UNSURE", None, 0.0, dict(votes), "Photos disagree. Needs an expert check."
        )

    confs = [c for l, c in preds if l == label and c >= min_conf]
    return Diagnosis(
        "CONFIRMED",
        label,
        sum(confs) / len(confs),
        dict(votes),
        f"{n}/{len(images)} photos agree.",
    )

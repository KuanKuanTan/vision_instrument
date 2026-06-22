from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch import nn


GESTURE_LABELS = [str(i) for i in range(1, 8)]


class SimpleGestureCNN(nn.Module):
    """A deeper CNN with batch normalization for classifying hand-sign digits 1-7."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def load_model(weights_path: str | Path | None, num_classes: int = 7) -> tuple[SimpleGestureCNN, bool]:
    model = SimpleGestureCNN(num_classes=num_classes)
    path = Path(weights_path) if weights_path else None
    if path and path.exists():
        try:
            state = torch.load(path, map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            return model, True
        except RuntimeError as exc:
            print(f"Warning: could not load weights from {path}: {exc}")

    model.eval()
    return model, False


def decode_prediction(logits: torch.Tensor, labels: Iterable[str]) -> tuple[str, float]:
    probs = torch.softmax(logits, dim=1)[0]
    score, index = torch.max(probs, dim=0)
    label_list = list(labels)
    return label_list[index.item()], float(score.item())

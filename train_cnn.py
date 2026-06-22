from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import SimpleGestureCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple hand-sign CNN.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root with class folders 1-7.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Path to save model weights.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    if len(dataset) < 14:
        raise ValueError("Dataset is too small. Please provide enough images for labels 1-7.")

    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleGestureCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                preds = model(images).argmax(dim=1)
                correct += int((preds == targets).sum().item())
                total += int(targets.size(0))

        avg_loss = running_loss / max(1, len(train_loader))
        accuracy = correct / max(1, total)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.4f} - val_acc: {accuracy:.2%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f"Saved weights to {args.output}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import SimpleGestureCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a hand-sign CNN.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root with class folders 1-7.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Path to save model weights.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((72, 72)),
            transforms.RandomCrop((64, 64)),
            transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.92, 1.08)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    return train_transform, eval_transform


def stratified_split(
    base_dataset: datasets.ImageFolder,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {}
    for index, (_, label) in enumerate(base_dataset.samples):
        by_class.setdefault(label, []).append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for indices in by_class.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        val_count = max(1, int(len(shuffled) * val_ratio))
        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    return train_indices, val_indices


def build_class_weights(dataset: Subset, num_classes: int) -> torch.Tensor:
    counts = [0] * num_classes
    for index in dataset.indices:
        _, label = dataset.dataset.samples[index]
        counts[label] += 1

    total = sum(counts)
    weights = []
    for count in counts:
        weights.append(total / max(1, num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_transform, eval_transform = build_transforms()
    base_dataset = datasets.ImageFolder(args.data_dir)
    if len(base_dataset) < 14:
        raise ValueError("Dataset is too small. Please provide enough images for labels 1-7.")

    train_indices, val_indices = stratified_split(base_dataset, val_ratio=0.2, seed=args.seed)
    train_set = Subset(datasets.ImageFolder(args.data_dir, transform=train_transform), train_indices)
    val_set = Subset(datasets.ImageFolder(args.data_dir, transform=eval_transform), val_indices)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleGestureCNN(num_classes=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = build_class_weights(train_set, num_classes=7).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_state = None
    best_accuracy = -1.0
    stale_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_total += int(targets.size(0))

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
        train_accuracy = train_correct / max(1, train_total)
        val_accuracy = correct / max(1, total)
        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"loss: {avg_loss:.4f} - train_acc: {train_accuracy:.2%} - val_acc: {val_accuracy:.2%}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}. Best val_acc: {best_accuracy:.2%}")
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    state_to_save = best_state if best_state is not None else model.state_dict()
    torch.save(state_to_save, args.output)
    print(f"Saved best weights to {args.output} (val_acc: {best_accuracy:.2%})")


if __name__ == "__main__":
    main()

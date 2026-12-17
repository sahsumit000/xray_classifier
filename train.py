"""Train: python train.py --data data/chest_xray"""
import argparse
import random
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from common import build_model, get_device, get_transforms


def patient_id(path):
    """Group images by patient so one person is never in both train and validation."""
    name = Path(path).stem
    match = re.match(r"(person\d+)_", name) or re.match(r"(?:NORMAL2-)?(IM-\d+)", name)
    return match.group(1) if match else name


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    total, preds, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            out = model(x)
            loss = loss_fn(out, y)
        if optimizer:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item() * len(y)
        preds += out.argmax(1).tolist()
        labels += y.tolist()
    return total / len(labels), balanced_accuracy_score(labels, preds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", default="model.pt")
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    root = Path(args.data) / "train"
    train_full = ImageFolder(root, transform=get_transforms(train=True))
    val_full = ImageFolder(root, transform=get_transforms())
    groups = [patient_id(path) for path, _ in train_full.samples]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(splitter.split(groups, groups=groups))

    train_dl = DataLoader(Subset(train_full, train_idx), args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(Subset(val_full, val_idx), args.batch_size, num_workers=2)

    device = get_device()
    model = build_model(len(train_full.classes), not args.no_pretrained).to(device)

    counts = np.bincount([train_full.targets[i] for i in train_idx],
                         minlength=len(train_full.classes))
    weights = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        scheduler.step()
        print(f"epoch {epoch}: train loss {tr_loss:.4f} bal-acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} bal-acc {va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": train_full.classes}, args.out)
            print(f"  saved {args.out}")


if __name__ == "__main__":
    main()

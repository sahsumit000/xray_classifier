"""Test-set metrics: python evaluate.py --data data/chest_xray"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from common import get_device, get_transforms, load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--model", default="model.pt")
    args = p.parse_args()

    device = get_device()
    model, classes = load_checkpoint(args.model, device)
    ds = ImageFolder(Path(args.data) / "test", transform=get_transforms())
    assert ds.classes == classes, f"Class mismatch: {ds.classes} vs {classes}"

    probs, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 32):
            probs += model(x.to(device)).softmax(1).cpu().tolist()
            labels += y.tolist()
    preds = [row.index(max(row)) for row in probs]

    ids = list(range(len(classes)))
    print(classification_report(labels, preds, labels=ids, target_names=classes, zero_division=0))
    if len(classes) == 2 and len(set(labels)) == 2:
        print(f"ROC AUC: {roc_auc_score(labels, [r[1] for r in probs]):.3f}")
    ConfusionMatrixDisplay.from_predictions(labels, preds, labels=ids, display_labels=classes)
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("Saved confusion_matrix.png")


if __name__ == "__main__":
    main()

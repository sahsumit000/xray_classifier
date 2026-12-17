"""Classify one image and save a Grad-CAM heatmap: python predict.py xray.jpeg"""
import argparse

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import IMG_SIZE, get_device, get_transforms, load_checkpoint


def predict(model, classes, image, device):
    """Return ({class: probability}, heatmap overlay for the top class)."""
    x = get_transforms()(image.convert("RGB")).unsqueeze(0).to(device)
    feats = F.relu(model.features(x))
    logits = model.classifier(F.adaptive_avg_pool2d(feats, 1).flatten(1))
    probs = logits.softmax(1)[0]
    grads = torch.autograd.grad(logits[0, probs.argmax()], feats)[0]
    cam = F.relu((grads.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, (IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()

    base = np.array(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=float) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = Image.fromarray((255 * (0.65 * base + 0.35 * heat)).astype(np.uint8))
    return dict(zip(classes, probs.detach().cpu().tolist())), overlay


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--model", default="model.pt")
    args = p.parse_args()
    device = get_device()
    model, classes = load_checkpoint(args.model, device)
    scores, overlay = predict(model, classes, Image.open(args.image), device)
    for name, score in scores.items():
        print(f"{name}: {score:.1%}")
    overlay.save("gradcam.png")
    print("Saved gradcam.png")

"""Shared model, transforms and helpers."""
import torch
from torch import nn
from torchvision import models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_SIZE = 224


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_transforms(train=False):
    steps = [transforms.Grayscale(3), transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:  # no horizontal flip: it would move the heart to the wrong side
        steps += [transforms.RandomRotation(7),
                  transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                  transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def build_model(num_classes, pretrained=True):
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]

"""Shared by training, Grad-CAM and later steps: device, network, preprocessing, loading."""

import os
from pathlib import Path

import certifi
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import v2

# Python from python.org has no root certificates, which breaks the weights download
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

CLASSES = ["moon", "potato"]
MODEL_PATH = Path("models/moon_or_potato.pt")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Resize without cropping (a crop could cut out a small moon), then normalise like ImageNet
preprocess = v2.Compose([
    v2.ToImage(),
    v2.Resize((224, 224), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(pretrained=True):
    """ResNet18 with a new two-class output layer."""
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def load_model(path=MODEL_PATH):
    """Return the trained model (ready for prediction) and its 'not sure' threshold."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = build_model(pretrained=False)
    net.load_state_dict(saved["weights"])
    return net.to(DEVICE).eval(), saved["threshold"]


@torch.no_grad()
def predict(net, images):
    """Class probabilities for a list of PIL images, as a CPU tensor [n, 2]."""
    batches = [torch.stack([preprocess(i) for i in images[k:k + 32]]) for k in range(0, len(images), 32)]
    return torch.cat([net(b.to(DEVICE)).softmax(1).cpu() for b in batches])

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
    """Create the network: a ready-made ResNet18 with a new last layer for our two classes.

    Args:
        pretrained: True to start from what ResNet18 already learned on millions of photos,
            False to start empty (used when our own trained weights are loaded afterwards).

    Returns:
        The network. Its last layer gives two scores: one for Moon, one for potato.
    """
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def load_model(path=MODEL_PATH):
    """Load the trained model from disk, ready to make predictions.

    Args:
        path: The saved model file.

    Returns:
        Two things: the network, and the "not sure" threshold (0.8) saved with it.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = build_model(pretrained=False)
    net.load_state_dict(saved["weights"])
    return net.to(DEVICE).eval(), saved["threshold"]


@torch.no_grad()
def predict(net, images):
    """Ask the model about one or more images.

    Args:
        net: The trained network.
        images: A list of images opened with Pillow.

    Returns:
        A table with one row per image and two columns: the Moon and potato probabilities.
    """
    all_probabilities = []
    # Look at 32 images at a time, so the memory does not fill up
    for start in range(0, len(images), 32):
        group = images[start:start + 32]
        batch = torch.stack([preprocess(img) for img in group]).to(DEVICE)
        scores = net(batch)
        probabilities = scores.softmax(1)     # turn raw scores into numbers that add up to 1
        all_probabilities.append(probabilities.cpu())
    return torch.cat(all_probabilities)

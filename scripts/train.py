"""Fine-tune ResNet18 on data/train and report on data/val. Never reads data/test.

python scripts/train.py                       # the real model
python scripts/train.py --no-background-aug   # comparison without background changes
"""

import argparse
import random
from pathlib import Path

import torch
from torch import nn

from augment import augment, swap_background
from model import CLASSES, DEVICE, MODEL_PATH, build_model, load_model, predict, preprocess
from organize_data import border_brightness, is_dark, load

SEED = 42
BATCH = 32
THRESHOLD = 0.8   # below this confidence the answer is "not sure"


def load_split(split):
    """Load data/<split> into memory as (image, class index, path)."""
    items = []
    for index, name in enumerate(CLASSES):
        for path in sorted(Path("data", split, name).glob("*.jpg")):
            img = load(path)
            img.thumbnail((512, 512))
            items.append((img, index, path))
    return items


def recalls(pred, truth):
    """Recall for each class."""
    return [((pred == c) & (truth == c)).sum().item() / max((truth == c).sum().item(), 1) for c in (0, 1)]


def swapped(items):
    """The images with their backgrounds swapped, always in the same way."""
    return [swap_background(img, CLASSES[y], random.Random(i)) for i, (img, y, _) in enumerate(items)]


def brightness_rule(train, images):
    """Baseline that never looks at the object: dark border = moon. Threshold fitted on train."""
    levels = [border_brightness(img) for img, _, _ in train]
    truth = torch.tensor([y for _, y, _ in train])
    best = max(range(5, 200), key=lambda t: sum(recalls(torch.tensor([int(v >= t) for v in levels]), truth)))
    return torch.tensor([int(border_brightness(img) >= best) for img in images])


def report(net, train, val):
    images = [img for img, _, _ in val]
    truth = torch.tensor([y for _, y, _ in val])
    probs = predict(net, images)
    conf, pred = probs.max(1)

    print("\nConfusion matrix (rows = truth)\n" + " " * 10 + "".join(f"{c:>8}" for c in CLASSES))
    for t, name in enumerate(CLASSES):
        print(f"{name:<10}" + "".join(f"{((truth == t) & (pred == p)).sum().item():>8}" for p in (0, 1)))
    for c, name in enumerate(CLASSES):
        hit = ((pred == c) & (truth == c)).sum().item()
        print(f"{name:<8} precision {hit / max((pred == c).sum().item(), 1):.2f}  recall {recalls(pred, truth)[c]:.2f}")

    print("\nRecall by real background")
    dark = torch.tensor([is_dark(img) for img in images])
    for c, name in enumerate(CLASSES):
        for label, mask in (("dark", dark), ("bright", ~dark)):
            group = (truth == c) & mask
            print(f"  {name:<7}{label:<7}{(pred[group] == c).sum().item()}/{group.sum().item()}")

    swap = swapped(val)
    print("\nRecall                      moon  potato")
    for name, p in (("model", pred), ("brightness rule", brightness_rule(train, images)),
                    ("model, swapped", predict(net, swap).argmax(1)),
                    ("brightness rule, swapped", brightness_rule(train, swap))):
        print(f"  {name:<25}" + "  ".join(f"{r:.2f}" for r in recalls(p, truth)))

    print("\n'Not sure' threshold")
    for t in (0.7, 0.8, 0.9):
        sure = conf >= t
        print(f"  {t}: answers {sure.float().mean():.0%}, correct when answering "
              f"{(pred[sure] == truth[sure]).float().mean():.1%}")
    for (_, y, path), p, c in zip(val, pred, conf):
        if p != y:
            print(f"  mistake: {path} -> {CLASSES[p]} ({c:.2f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-background-aug", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    path = MODEL_PATH.with_stem("no_background_aug") if args.no_background_aug else MODEL_PATH
    path.parent.mkdir(exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)
    train, val = load_split("train"), load_split("val")
    net = build_model().to(DEVICE)
    print(f"Training on {DEVICE}: {len(train)} images, validating on {len(val)}")

    # The rarer class counts for more in the loss
    counts = torch.bincount(torch.tensor([y for _, y, _ in train]))
    loss_fn = nn.CrossEntropyLoss(weight=(len(train) / (2 * counts)).to(DEVICE))
    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
    optimiser = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": body, "lr": 1e-4}])

    val_images, val_truth = [img for img, _, _ in val], torch.tensor([y for _, y, _ in val])
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        random.shuffle(train)
        total = 0
        for k in range(0, len(train), BATCH):
            batch = train[k:k + BATCH]
            x = torch.stack([preprocess(augment(img, CLASSES[y], not args.no_background_aug))
                             for img, y, _ in batch]).to(DEVICE)
            loss = loss_fn(net(x), torch.tensor([y for _, y, _ in batch]).to(DEVICE))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        net.eval()
        probs = predict(net, val_images)
        val_loss = nn.functional.nll_loss(probs.clamp_min(1e-8).log(), val_truth).item()
        note = ""
        if val_loss < best:
            best, note = val_loss, "  saved"
            torch.save({"weights": net.state_dict(), "threshold": THRESHOLD}, path)
        print(f"epoch {epoch:2}  train loss {total / len(train):.3f}  val loss {val_loss:.3f}  "
              f"val accuracy {(probs.argmax(1) == val_truth).float().mean():.2f}{note}", flush=True)

    # Report on the saved model, reloaded from disk
    report(load_model(path)[0], train, val)


if __name__ == "__main__":
    main()

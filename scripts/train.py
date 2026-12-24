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

SEED = 42         # a fixed start for the random numbers, so training can be repeated
BATCH = 32        # how many images the model studies at a time
THRESHOLD = 0.8   # below this confidence the answer is "not sure"


def load_split(split):
    """Load all images of one split into memory.

    Args:
        split: "train", "val" or "test".

    Returns:
        A list with (image, class number, file path) for each photo. Class 0 is moon, 1 is potato.
    """
    items = []
    for index, name in enumerate(CLASSES):
        for path in sorted(Path("data", split, name).glob("*.jpg")):
            img = load(path)
            img.thumbnail((512, 512))
            items.append((img, index, path))
    return items


def recalls(pred, truth):
    """Work out the recall for each class: the share of real moons (and real potatoes) that were found.

    Args:
        pred: The model's answers, as class numbers.
        truth: The right answers, as class numbers.

    Returns:
        A list with two numbers from 0 to 1: moon recall and potato recall.
    """
    result = []
    for c in (0, 1):
        is_class = truth == c
        found = (pred == c) & is_class
        result.append(found.sum().item() / max(is_class.sum().item(), 1))   # max() avoids dividing by 0
    return result


def swapped(items):
    """Swap the background of every image, always in the same way.

    Args:
        items: Images from load_split().

    Returns:
        A list of changed images, in the same order.
    """
    result = []
    for number, (img, y, _) in enumerate(items):
        rng = random.Random(number)   # a fixed start number per image, so the result never changes
        result.append(swap_background(img, CLASSES[y], rng))
    return result


def brightness_rule(train, images):
    # Try every brightness limit on the training images and keep the best one
    """A deliberately silly rival for the model: "a dark border means Moon". It never looks at the object.
    If the model were no better than this, it would only have learned to look at the background.

    Args:
        train: Training images, used to choose the best brightness limit.
        images: The images to answer.

    Returns:
        The rule's answers, as class numbers.
    """
    levels = [border_brightness(img) for img, _, _ in train]
    truth = torch.tensor([y for _, y, _ in train])
    best_limit, best_score = None, -1
    for limit in range(5, 200):
        guesses = torch.tensor([int(level >= limit) for level in levels])   # 0 = moon, 1 = potato
        score = sum(recalls(guesses, truth))
        if score > best_score:
            best_limit, best_score = limit, score
    return torch.tensor([int(border_brightness(img) >= best_limit) for img in images])


def report(net, train, val):
    """Print how well the model does on the validation images.

    Args:
        net: The trained network.
        train: Training images, needed for the brightness rule.
        val: Validation images.
    """
    images = [img for img, _, _ in val]
    truth = torch.tensor([y for _, y, _ in val])
    probs = predict(net, images)
    conf, pred = probs.max(1)

    # Confusion matrix: what the images are, against what the model said
    print("\nConfusion matrix (rows = truth)\n" + " " * 10 + "".join(f"{c:>8}" for c in CLASSES))
    for t, name in enumerate(CLASSES):
        print(f"{name:<10}" + "".join(f"{((truth == t) & (pred == p)).sum().item():>8}" for p in (0, 1)))
    # Precision: when it says "moon", how often is that right?
    # Recall: of all the real moons, how many did it find?
    for c, name in enumerate(CLASSES):
        hit = ((pred == c) & (truth == c)).sum().item()
        print(f"{name:<8} precision {hit / max((pred == c).sum().item(), 1):.2f}  recall {recalls(pred, truth)[c]:.2f}")

    print("\nRecall by real background")
    dark = torch.tensor([is_dark(img) for img in images])
    for c, name in enumerate(CLASSES):
        for label, mask in (("dark", dark), ("bright", ~dark)):
            group = (truth == c) & mask
            print(f"  {name:<7}{label:<7}{(pred[group] == c).sum().item()}/{group.sum().item()}")

    # Compare the model with the simple brightness rule, also with swapped backgrounds
    swap = swapped(val)
    print("\nRecall                      moon  potato")
    for name, p in (("model", pred), ("brightness rule", brightness_rule(train, images)),
                    ("model, swapped", predict(net, swap).argmax(1)),
                    ("brightness rule, swapped", brightness_rule(train, swap))):
        print(f"  {name:<25}" + "  ".join(f"{r:.2f}" for r in recalls(p, truth)))

    # How would other "not sure" limits have worked?
    print("\n'Not sure' threshold")
    for t in (0.7, 0.8, 0.9):
        sure = conf >= t
        print(f"  {t}: answers {sure.float().mean():.0%}, correct when answering "
              f"{(pred[sure] == truth[sure]).float().mean():.1%}")
    # List every mistake
    for (_, y, path), p, c in zip(val, pred, conf):
        if p != y:
            print(f"  mistake: {path} -> {CLASSES[p]} ({c:.2f})")


def main():
    # Read the options typed on the command line
    """Train the model, save the best version and print a report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-background-aug", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    path = MODEL_PATH.with_stem("no_background_aug") if args.no_background_aug else MODEL_PATH
    path.parent.mkdir(exist_ok=True)

    # Load the images and the network
    random.seed(SEED)
    torch.manual_seed(SEED)
    train, val = load_split("train"), load_split("val")
    net = build_model().to(DEVICE)
    print(f"Training on {DEVICE}: {len(train)} images, validating on {len(val)}")

    # The rarer class counts for more in the loss
    counts = torch.bincount(torch.tensor([y for _, y, _ in train]))
    loss_fn = nn.CrossEntropyLoss(weight=(len(train) / (2 * counts)).to(DEVICE))

    # The new last layer learns fast. The rest already knows a lot, so it changes slowly
    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
    optimiser = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": body, "lr": 1e-4}])

    val_images = [img for img, _, _ in val]
    val_truth = torch.tensor([y for _, y, _ in val])
    best = float("inf")   # the lowest validation loss so far
    for epoch in range(1, args.epochs + 1):
        # One epoch = studying every training image once, in a random order
        net.train()
        random.shuffle(train)
        total = 0
        for k in range(0, len(train), BATCH):
            batch = train[k:k + BATCH]
            x = torch.stack([preprocess(augment(img, CLASSES[y], not args.no_background_aug))
                             for img, y, _ in batch]).to(DEVICE)
            answers = torch.tensor([y for _, y, _ in batch]).to(DEVICE)
            loss = loss_fn(net(x), answers)   # how wrong was the model?
            optimiser.zero_grad()
            loss.backward()                   # work out which weights caused the mistakes
            optimiser.step()                  # change those weights a little
            total += loss.item() * len(batch)

        # Practice quiz: check the validation images, and save the model if it is the best so far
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

"""Final evaluation. The test set is meant to be used once.

python scripts/evaluate.py --split val    # trial run, prints only
python scripts/evaluate.py --split test   # writes TEST_RESULTS.md, refuses to run again
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import torch

from model import CLASSES, MODEL_PATH, load_model, predict
from organize_data import is_dark
from train import brightness_rule, load_split

RESULTS = Path("TEST_RESULTS.md")
# The model chosen in milestone 2. The test stops if the file has changed since.
MODEL_SHA256 = "de5b8261a49dad4502f484fc5b05a4a4cdf2789eaab498ede924b4f6ff2e25cf"
MOON, POTATO, UNSURE = 0, 1, 2   # each answer gets a number
GROUPS = ["open-licence moons", "unpublished Moon photos", "potatoes"]


def percent(part, whole):
    """Write a share as text, for example "96.7% (29/30)".

    Args:
        part: How many.
        whole: Out of how many.

    Returns:
        The text, or "n/a" if there is nothing to divide by.
    """
    return f"{part / whole:.1%} ({part}/{whole})" if whole else "n/a"


def interval(k, n, z=1.96):
    """Work out how much a score could be down to luck (the 95% Wilson range).
    With few images the range is wide, because one lucky photo makes a big difference.

    Args:
        k: How many were correct.
        n: Out of how many.
        z: 1.96 is the standard number for 95%.

    Returns:
        Text such as "83% to 99%".
    """
    if not n:
        return "n/a"
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{max(0, mid - half):.0%} to {min(1, mid + half):.0%}"


def table(header, rows):
    """Build a table in Markdown, the format used by the README.

    Args:
        header: The column names.
        rows: A list of rows, each a list of cells.

    Returns:
        The table as text.
    """
    lines = [header, ["---"] * len(header)] + rows
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def class_metrics(answer, truth):
    """Work out precision and recall for each class. "Not sure" counts against recall only.

    Args:
        answer: The model's answers, as numbers.
        truth: The right answers, as numbers.

    Returns:
        One table row per class: name, precision, recall.
    """
    rows = []
    for c, name in enumerate(CLASSES):
        hit = ((answer == c) & (truth == c)).sum().item()
        rows.append([name, percent(hit, (answer == c).sum().item()), percent(hit, (truth == c).sum().item())])
    return rows


def build_report(split, sha):
    """Run the model on a split and write the whole report.

    Args:
        split: "val" for a trial run, or "test" for the final exam.
        sha: The checksum of the model file, to show which model was tested.

    Returns:
        The report as Markdown text.
    """
    net, threshold = load_model()
    items = load_split(split)
    images = [img for img, _, _ in items]
    truth = torch.tensor([y for _, y, _ in items])
    group = torch.tensor([2 if y == POTATO else int(p.name.startswith("mine_")) for _, y, p in items])
    dark = torch.tensor([is_dark(img) for img in images])
    conf, guess = predict(net, images).max(1)                       # every image answered
    answer = torch.where(conf >= threshold, guess, UNSURE)          # with "not sure"
    rule = brightness_rule(load_split("train"), images)

    # Each group is (number, name, mask). A mask marks which images belong to the group
    groups = [(g, name, group == g) for g, name in enumerate(GROUPS) if (group == g).any()]
    out = [f"# Results on the {split} set",
           f"Model SHA-256 `{sha[:12]}`, \"not sure\" below {threshold:.0%} confidence, {len(items)} images."]

    # Confusion matrices: what the images are, against what the model said
    out += ["## Confusion matrix (with \"not sure\")", table(
        ["Truth", "said Moon", "said potato", "not sure", "total"],
        [[name] + [((answer == a) & m).sum().item() for a in (MOON, POTATO, UNSURE)] + [m.sum().item()]
         for _, name, m in groups])]
    out += ["## Confusion matrix (every image answered)", table(
        ["Truth", "said Moon", "said potato", "total"],
        [[name] + [((guess == a) & m).sum().item() for a in (MOON, POTATO)] + [m.sum().item()]
         for _, name, m in groups])]

    # One row of results per group
    rows = []
    for _, name, m in groups:
        n, sure = m.sum().item(), m & (answer != UNSURE)
        best, right = ((guess == truth) & m).sum().item(), ((answer == truth) & m).sum().item()
        rows.append([name, percent(best, n), interval(best, n), percent(right, n),
                     percent(sure.sum().item() - right, n), percent(n - sure.sum().item(), n),
                     percent(right, sure.sum().item())])
    out += ["## Results per group", table(
        ["Group", "Recall, every image answered", "95% range", "Correct, with \"not sure\"",
         "Wrong", "Not sure", "Accuracy when it answers"], rows)]

    # Precision and recall, with and without the unpublished photos
    out += ["## Precision and recall per class"]
    subsets = [("all images", torch.ones_like(dark))]
    if (group == 1).any():
        subsets.append(("open-licence moons and potatoes only", group != 1))
    for name, m in subsets:
        for how, a in (("every image answered", guess), ("with \"not sure\"", answer)):
            out += [f"**{name}, {how}**", table(["Class", "Precision", "Recall"], class_metrics(a[m], truth[m]))]
    out.append("With \"not sure\", unsure images count as missed in recall and are left out of precision.")

    # Dark and bright backgrounds separately, next to the brightness-only rule
    rows = []
    for _, name, m in groups:
        for label, d in (("dark", dark), ("bright", ~dark)):
            b = m & d
            n = b.sum().item()
            rows.append([name, label, percent(((guess == truth) & b).sum().item(), n),
                         ((answer == UNSURE) & b).sum().item(), percent(((rule == truth) & b).sum().item(), n)])
    out += ["## By background", table(["Group", "Background", "Recall, every image answered", "Not sure",
                                       "Brightness-only rule"], rows)]

    # Every image that was not answered correctly
    rows = [[p.name, GROUPS[g], CLASSES[b], f"{c:.2f}", "wrong" if a != UNSURE else "not sure"]
            for (_, y, p), g, b, c, a in zip(items, group, guess, conf, answer) if a != y]
    out += ["## Wrong and \"not sure\" images",
            table(["Image", "Group", "Best guess", "Confidence", "Result"], rows) if rows else "None."]
    return "\n\n".join(out) + "\n"


def main():
    """Check that the exam may be taken, run it and print the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    split = parser.parse_args().split
    # The final exam may only be taken once
    if split == "test" and RESULTS.exists():
        sys.exit(f"{RESULTS} already exists: the test set has been used and must not be run again.")
    # Make sure this is exactly the model that was chosen before the test
    sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if sha != MODEL_SHA256:
        sys.exit("The model file is not the one chosen in milestone 2.")
    text = build_report(split, sha)
    if split == "test":
        RESULTS.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

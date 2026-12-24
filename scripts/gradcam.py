"""Grad-CAM: show which parts of an image push the model towards each class.

python scripts/gradcam.py                 # grid of varied validation images
python scripts/gradcam.py a.jpg b.jpg     # grid of your own choice of images
python scripts/gradcam.py --test          # every test image, on numbered pages
python scripts/gradcam.py --readme        # the two README figures, in docs/
Add --model <path> to inspect another saved model.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from model import CLASSES, DEVICE, MODEL_PATH, load_model, predict, preprocess
from organize_data import border_brightness, is_dark, load
from train import load_split, swapped

TILE = 190
FONT = ImageFont.load_default(size=13)
OLD_MODEL = MODEL_PATH.with_stem("no_background_aug")

# README figure: chosen before seeing any of their heatmaps. Two unpublished photos and one
# bright potato are added by rule in readme_figures(). None are CC BY-SA.
README_TEST = [("faint daytime Moon", "moon/open_commons_51974764"), ("Moon, dark", "moon/open_commons_143439934"),
               ("Moon, bright", "moon/open_commons_162611353"), ("potato, dark", "potato/open_oi_14140d1b2f37a7fe"),
               ("potatoes, dark", "potato/open_oi_1ec8d35b37cef3ba")]
BEFORE_AFTER = "open_oi_8470c00a511818ea"   # a validation potato moved to a dark background


def gradcam(net, img):
    """Find out which areas of an image pushed the model towards each answer.

    Args:
        net: The trained network.
        img: The image to explain.

    Returns:
        Two things: the Moon and potato probabilities, and a 7 x 7 heatmap for each class.
        In a heatmap 0 means "did not matter" and 1 means "mattered most".
    """
    # A hook lets us look inside the network: it keeps the output of the last picture-like layer
    kept = {}
    hook = net.layer4.register_forward_hook(lambda module, inputs, output: kept.update(maps=output))
    scores = net(preprocess(img).unsqueeze(0).to(DEVICE))[0]
    hook.remove()
    # For each class: which parts of that layer pushed the score up?
    heatmaps = []
    for score in scores:
        grad = torch.autograd.grad(score, kept["maps"], retain_graph=True)[0]
        weights = grad.mean((2, 3), keepdim=True)              # importance of each feature map
        heatmaps.append((weights * kept["maps"]).sum(1)[0].relu())
    heatmaps = torch.stack(heatmaps).detach().cpu()
    return scores.softmax(0).detach().cpu(), heatmaps / heatmaps.max().clamp_min(1e-8)


def overlay(img, heat):
    """Draw a heatmap over an image: dimmed grey, lit up in red where the heatmap is strong.

    Args:
        img: The image.
        heat: One heatmap from gradcam().

    Returns:
        The combined image.
    """
    mask = Image.fromarray((heat * 255).byte().numpy()).resize(img.size, Image.Resampling.BICUBIC)
    dim = img.convert("L").convert("RGB").point(lambda v: v // 2 + 40)
    return Image.composite(Image.blend(dim, Image.new("RGB", img.size, (255, 40, 0)), 0.65), dim, mask)


def bright_area(img):
    """Measure how much of the image is clearly brighter than its border. A small Moon gives a low number.

    Args:
        img: The image to measure.

    Returns:
        A share from 0 to 1.
    """
    limit = border_brightness(img) + 50
    return sum(v > limit for v in img.convert("L").resize((64, 64)).tobytes()) / 64 ** 2


def pick_validation(net, threshold):
    """Pick a varied set of validation images, plus every mistake and "not sure" answer.

    Args:
        net: The trained network.
        threshold: Below this confidence the answer is "not sure".

    Returns:
        A list with a title and an image for each pick.
    """
    val = load_split("val")
    conf, pred = predict(net, [img for img, _, _ in val]).max(1)
    swap = swapped(val)
    moons = [i for i, item in enumerate(val) if item[1] == 0]
    potatoes = [i for i, item in enumerate(val) if item[1] == 1]
    dark = {i for i, item in enumerate(val) if is_dark(item[0])}
    # [::14] means "every 14th image" and [:3] means "the first three"
    groups = {
        "mistake": [i for i in range(len(val)) if pred[i] != val[i][1]],
        "not sure": [i for i in range(len(val)) if conf[i] < threshold],
        "small moon": sorted((i for i in moons if i in dark), key=lambda i: bright_area(val[i][0]))[:2],
        "dark moon": [i for i in moons if i in dark][::14][:3],
        "bright moon": [i for i in moons if i not in dark][:3],
        "dark potato": [i for i in potatoes if i in dark][:3],
        "tight crop": [i for i in potatoes if "open_oi_" in val[i][2].name][::10][:2],
        "bright potato": [i for i in potatoes if i not in dark and "commons" in val[i][2].name][::6][:3],
    }
    picks = [(name, val[i][0]) for name, group in groups.items() for i in group]
    picks += [("potato moved to dark", swap[i]) for i in potatoes[::20]]
    picks += [("moon moved to sky", swap[i]) for i in [m for m in moons if m in dark][::20]]
    return picks


def draw_sheet(cells, out, columns=2):
    """Draw images side by side with their heatmaps: photo, why Moon, why potato.

    Args:
        cells: A list with (title, image, network, threshold) for each image.
        out: Where to save the picture.
        columns: How many images go next to each other.
    """
    cell_width, row_height = 3 * TILE + 14, TILE + 40
    sheet = Image.new("RGB", (columns * cell_width - 12, -(-len(cells) // columns) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (name, img, net, threshold) in enumerate(cells):
        probs, heatmaps = gradcam(net, img)
        x, y = (n % columns) * cell_width, (n // columns) * row_height
        small = img.resize((TILE - 4, TILE - 4))
        best = int(probs.argmax())
        answer = f"says {CLASSES[best]}" if probs[best] >= threshold else f"not sure ({CLASSES[best]}?)"
        draw.text((x + 2, y + 3), f"{name}: {answer}, {probs[best]:.0%}", fill="black", font=FONT)
        for k, (label, tile) in enumerate((("photo", small), ("why Moon", overlay(small, heatmaps[0])),
                                           ("why potato", overlay(small, heatmaps[1])))):
            draw.text((x + k * TILE + 2, y + 19), label, fill="dimgray", font=FONT)
            sheet.paste(tile, (x + k * TILE + 2, y + 36))
    out.parent.mkdir(exist_ok=True)
    sheet.save(out, quality=92)
    print(f"Saved {len(cells)} images to {out}")


def test_pages(net, columns=5, rows=8, size=150):
    """Draw every test image next to the heatmap for the model's answer, on numbered pages.

    Args:
        net: The trained network.
        columns: Images next to each other on a page.
        rows: Images below each other on a page.
        size: The size of each image in pixels.
    """
    items, correct = load_split("test"), 0
    for start in range(0, len(items), columns * rows):
        sheet = Image.new("RGB", (columns * (2 * size + 8), rows * (size + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for n, (img, y, path) in enumerate(items[start:start + columns * rows]):
            probs, heatmaps = gradcam(net, img)
            best = int(probs.argmax())
            correct += best == y
            left, top = (n % columns) * (2 * size + 8), (n // columns) * (size + 16)
            small = img.resize((size - 2, size - 2))
            draw.text((left + 2, top), f"{start + n} {path.stem[:22]} {CLASSES[best]} {probs[best]:.2f}",
                      fill="black" if best == y else "red")
            sheet.paste(small, (left, top + 14))
            sheet.paste(overlay(small, heatmaps[best]), (left + size, top + 14))
        out = Path("results") / f"gradcam_test_{start // (columns * rows) + 1}.jpg"
        out.parent.mkdir(exist_ok=True)
        sheet.save(out, quality=90)
    print(f"Saved {len(items)} test images to results/, {correct} correct")


def readme_figures(net, threshold):
    """Draw the two heatmap pictures used in the README.

    Args:
        net: The final model.
        threshold: Below this confidence the answer is "not sure".
    """
    test = Path("data/test")
    mine = sorted((test / "moon").glob("mine_*.jpg"))
    with open("sources.csv", newline="", encoding="utf-8") as f:
        free = {Path(r["file"]).stem for r in csv.DictReader(f) if r["license"].startswith(("CC0", "CC BY "))}
    bright = next(p for p in sorted((test / "potato").glob("*.jpg"))
                  if p.stem.removeprefix("open_") in free and not is_dark(load(p)))
    chosen = [(name, test / f"{file}.jpg") for name, file in README_TEST]
    chosen[3:3] = [("unpublished photo", mine[len(mine) // 3]), ("unpublished photo", mine[2 * len(mine) // 3])]
    chosen.append(("potato, bright", bright))
    print("README figure:", ", ".join(p.stem for _, p in chosen))
    draw_sheet([(name, load(p), net, threshold) for name, p in chosen], Path("docs/gradcam_test.jpg"))

    val = load_split("val")
    img = swapped(val)[[p.stem for _, _, p in val].index(BEFORE_AFTER)]
    old_net, old_threshold = load_model(OLD_MODEL)
    draw_sheet([("Old model", img, old_net, old_threshold), ("Final model", img, net, threshold)],
               Path("docs/gradcam_before_after.jpg"))


def main():
    """Read the options typed on the command line and draw the right pictures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--readme", action="store_true")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    net, threshold = load_model(args.model)
    if args.test:
        return test_pages(net)
    if args.readme:
        return readme_figures(net, threshold)
    picks = [(Path(p).name[:24], load(p)) for p in args.images] or pick_validation(net, threshold)
    draw_sheet([(name, img, net, threshold) for name, img in picks],
               Path("results") / f"gradcam_{args.model.stem}.jpg")


if __name__ == "__main__":
    main()

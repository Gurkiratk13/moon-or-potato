"""Grad-CAM: show which parts of an image push the model towards each class.

python scripts/gradcam.py                 # grid of varied validation images
python scripts/gradcam.py a.jpg b.jpg     # grid of your own choice of images
Add --model <path> to inspect another saved model.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from model import CLASSES, DEVICE, MODEL_PATH, load_model, predict, preprocess
from organize_data import border_brightness, is_dark, load
from train import load_split, swapped

TILE = 190


def gradcam(net, img):
    """Return class probabilities and one 7x7 heatmap per class, on a shared 0-1 scale."""
    kept = {}
    hook = net.layer4.register_forward_hook(lambda module, inputs, output: kept.update(maps=output))
    scores = net(preprocess(img).unsqueeze(0).to(DEVICE))[0]
    hook.remove()
    heatmaps = []
    for score in scores:
        grad = torch.autograd.grad(score, kept["maps"], retain_graph=True)[0]
        weights = grad.mean((2, 3), keepdim=True)              # importance of each feature map
        heatmaps.append((weights * kept["maps"]).sum(1)[0].relu())
    heatmaps = torch.stack(heatmaps).detach().cpu()
    return scores.softmax(0).detach().cpu(), heatmaps / heatmaps.max().clamp_min(1e-8)


def overlay(img, heat):
    """Dim the image and light it up in red where the heatmap is strong."""
    mask = Image.fromarray((heat * 255).byte().numpy()).resize(img.size, Image.Resampling.BICUBIC)
    dim = img.convert("L").convert("RGB").point(lambda v: v // 2 + 40)
    return Image.composite(Image.blend(dim, Image.new("RGB", img.size, (255, 40, 0)), 0.65), dim, mask)


def bright_area(img):
    """Share of the image clearly brighter than its border: small for a small moon."""
    limit = border_brightness(img) + 50
    return sum(v > limit for v in img.convert("L").resize((64, 64)).tobytes()) / 64 ** 2


def pick_validation(net, threshold):
    """A varied set of validation images, plus every mistake and 'not sure' answer."""
    val = load_split("val")
    conf, pred = predict(net, [img for img, _, _ in val]).max(1)
    swap = swapped(val)
    moons = [i for i, item in enumerate(val) if item[1] == 0]
    potatoes = [i for i, item in enumerate(val) if item[1] == 1]
    dark = {i for i, item in enumerate(val) if is_dark(item[0])}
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    net, threshold = load_model(args.model)
    picks = [(Path(p).name, load(p)) for p in args.images] or pick_validation(net, threshold)

    columns, row_height = 2, TILE + 18
    sheet = Image.new("RGB", (columns * (3 * TILE + 14), -(-len(picks) // columns) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (name, img) in enumerate(picks):
        probs, heatmaps = gradcam(net, img)
        x, y = (n % columns) * (3 * TILE + 14), (n // columns) * row_height
        small = img.resize((TILE - 4, TILE - 4))
        best = int(probs.argmax())
        answer = CLASSES[best] if probs[best] >= threshold else f"not sure ({CLASSES[best]}?)"
        draw.text((x + 2, y + 3), f"{name[:24]} -> {answer} {probs[best]:.2f}", fill="black")
        draw.text((x + 3 * TILE - 70, y + 3), "why potato", fill="black")
        draw.text((x + 2 * TILE - 60, y + 3), "why Moon", fill="black")
        for k, tile in enumerate((small, overlay(small, heatmaps[0]), overlay(small, heatmaps[1]))):
            sheet.paste(tile, (x + k * TILE + 2, y + 18))
    out = Path("results") / f"gradcam_{args.model.stem}.jpg"
    out.parent.mkdir(exist_ok=True)
    sheet.save(out, quality=92)
    print(f"Saved {len(picks)} images to {out}")


if __name__ == "__main__":
    main()

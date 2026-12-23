"""Split the reviewed images in raw/ into data/{train,val,test}/{moon,potato}/.

Run from the project root:  python scripts/organize_data.py
data/ is rebuilt from scratch each time, and the same input gives the same split.
"""

import csv
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps, ImageStat

RAW, DATA = Path("raw"), Path("data")
MY_MOON = RAW / "my_moon"          # unpublished photos: only ever used in test
SPLITS = ("test", "val", "train")  # order in which splits are filled
TARGETS = {"moon": {"test": 30, "val": 50, "train": 200},
           "potato": {"test": 50, "val": 50, "train": 200}}
MAX_SIDE = 1000
DARK = 70             # mean border brightness (0-255) below this counts as dark
DUPLICATE = 0.985     # thumbnails correlating more than this are treated as duplicates
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load(path):
    """Open an image upright, as RGB, shrunk to MAX_SIDE."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def save(img, path):
    """Save the pixels only, so no metadata (such as location) is kept."""
    out = Image.new("RGB", img.size)
    out.paste(img)
    out.save(path, quality=92)


def fingerprint(img):
    """Small greyscale thumbnail as a zero-mean, unit-length vector."""
    px = img.convert("L").resize((24, 24)).tobytes()
    mean = sum(px) / len(px)
    centred = [v - mean for v in px]
    length = math.hypot(*centred) or 1
    return [v / length for v in centred]


def border_brightness(img):
    """Mean brightness (0-255) of the outer 10% border of the image."""
    small = img.convert("L").resize((50, 50))
    small.paste(0, (5, 5, 45, 45))                       # blank out the middle
    return ImageStat.Stat(small).sum[0] / (50 * 50 - 40 * 40)


def is_dark(img):
    return border_brightness(img) < DARK


def load_rejected():
    """Paths (relative to raw/) of images dropped during review."""
    with open("rejected.txt", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def load_candidates(rejected):
    """Read reviewed, de-duplicated images as {class: [item, ...]}."""
    with open("sources.csv", newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["file"])
    items, prints = defaultdict(list), defaultdict(list)
    duplicates = 0
    for row in rows:
        path = RAW / row["file"]
        if row["file"] in rejected or not path.exists():
            continue
        img = load(path)
        fp = fingerprint(img)
        # The dot product of two fingerprints is their correlation (1 = identical)
        if any(math.sumprod(fp, other) > DUPLICATE for other in prints[row["class"]]):
            duplicates += 1
            continue
        prints[row["class"]].append(fp)
        # Photos with no named author each form their own group
        author = row["author"].lower()
        group = row["file"] if author == "unknown" else author
        items[row["class"]].append({"path": path, "group": group, "dark": is_dark(img)})
    print(f"Skipped {len(rejected)} rejected and {duplicates} near-duplicate images")
    return items


def split(items, targets, rng):
    """Assign whole author groups to splits until each split reaches its target."""
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    pool = [groups[k] for k in sorted(groups)]
    rng.shuffle(pool)
    result = {}
    for name in SPLITS:
        left = [i for g in pool for i in g]
        dark_left = sum(i["dark"] for i in left)
        if name == "test":
            # Aim for half dark, but never take over a third of them: training needs them too
            want_dark = min(0.5, dark_left / 3 / targets[name])
        else:
            want_dark = dark_left / max(len(left), 1)
        chosen = []
        while len(chosen) < targets[name] and pool:
            need_dark = sum(i["dark"] for i in chosen) < want_dark * (len(chosen) + 1)
            room = targets[name] - len(chosen)
            fits = [g for g in pool if len(g) <= room]
            if not fits:
                break
            # First group that fits and has the background type we need, else any that fits
            pick = next((g for g in fits if g[0]["dark"] == need_dark), fits[0])
            pool.remove(pick)
            chosen += pick
        result[name] = chosen
    return result


def main():
    rejected = load_rejected()
    items = load_candidates(rejected)
    if DATA.exists():
        shutil.rmtree(DATA)
    rng = random.Random(42)
    counts = {}
    for label, targets in TARGETS.items():
        for name, chosen in split(items[label], targets, rng).items():
            folder = DATA / name / label
            folder.mkdir(parents=True)
            for item in chosen:
                save(load(item["path"]), folder / f"open_{item['path'].stem}.jpg")
            counts[name, label] = (len(chosen), sum(i["dark"] for i in chosen))

    # Unpublished photos go to test only, with their own prefix so they can be reported separately
    mine = sorted(p for p in MY_MOON.glob("*") if p.suffix.lower() in PHOTO_TYPES
                  and f"my_moon/{p.name}" not in rejected)
    for p in mine:
        save(load(p), DATA / "test" / "moon" / f"mine_{p.stem}.jpg")

    print(f"\n{'split':<7}{'class':<9}{'images':>7}{'dark background':>18}")
    for name in reversed(SPLITS):
        for label in TARGETS:
            n, dark = counts[name, label]
            print(f"{name:<7}{label:<9}{n:>7}{dark:>18}")
    print(f"\nTest moons: {counts['test', 'moon'][0]} open-licence + {len(mine)} unpublished")
    if not mine:
        print(f"The unpublished Moon photos are missing: put them in {MY_MOON}/ and rerun.")


if __name__ == "__main__":
    main()

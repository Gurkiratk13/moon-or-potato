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
    """Open a photo and prepare it for the dataset.

    Args:
        path: The photo file.

    Returns:
        The image: upright, in colour (RGB), and at most MAX_SIDE pixels on its longest side.
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def save(img, path):
    """Save only the pixels of an image, so no hidden information (such as location) is kept.

    Args:
        img: The image to save.
        path: Where to save it.
    """
    out = Image.new("RGB", img.size)
    out.paste(img)
    out.save(path, quality=92)


def fingerprint(img):
    """Describe an image in 576 numbers, so two images can be compared quickly.

    The image is shrunk to 24 x 24 grey pixels. Overall brightness and contrast are removed,
    so a slightly lighter copy of a photo still gets the same fingerprint.

    Args:
        img: The image to describe.

    Returns:
        A list of 576 numbers.
    """
    px = img.convert("L").resize((24, 24)).tobytes()
    mean = sum(px) / len(px)
    centred = [v - mean for v in px]
    length = math.hypot(*centred) or 1
    return [v / length for v in centred]


def border_brightness(img):
    """Measure how bright the background is, by looking only at the outer 10% of the image.

    Args:
        img: The image to measure.

    Returns:
        The average brightness, from 0 (black) to 255 (white).
    """
    small = img.convert("L").resize((50, 50))
    small.paste(0, (5, 5, 45, 45))                       # blank out the middle
    return ImageStat.Stat(small).sum[0] / (50 * 50 - 40 * 40)


def is_dark(img):
    """Decide whether an image has a dark background.

    Args:
        img: The image to check.

    Returns:
        True if the border is darker than the DARK limit, otherwise False.
    """
    return border_brightness(img) < DARK


def load_rejected():
    """Read the list of photos that were thrown out during review.

    Returns:
        A set of file names, relative to the raw/ folder.
    """
    rejected = set()
    with open("rejected.txt", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):   # skip empty lines and comments
                rejected.add(line.strip())
    return rejected


def load_candidates(rejected):
    """Read all photos that passed the review, leaving out near-duplicates.

    Args:
        rejected: The file names returned by load_rejected().

    Returns:
        A dictionary with a list of images for "moon" and one for "potato". Each image has its
        file path, its author group, and whether its background is dark.
    """
    with open("sources.csv", newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["file"])
    items = defaultdict(list)    # the images we keep, per class
    prints = defaultdict(list)   # their fingerprints, to recognise duplicates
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


def count_dark(items):
    """Count the images with a dark background.

    Args:
        items: A list of images from load_candidates().

    Returns:
        The number of dark ones.
    """
    return sum(item["dark"] for item in items)


def split(items, targets, rng):
    # Put all images by the same author in one group
    """Divide the images over test, val and train.

    Images by the same author always stay together. Otherwise the model could be tested on
    photos that look almost the same as the ones it learned from.

    Args:
        items: The images of one class.
        targets: How many images each split should get.
        rng: The random number generator, used to shuffle.

    Returns:
        A dictionary with the chosen images for "test", "val" and "train".
    """
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)

    # Shuffle the groups. "rng" has a fixed start number, so the order is the same every time
    pool = [groups[author] for author in sorted(groups)]
    rng.shuffle(pool)

    result = {}
    for name in SPLITS:
        # How many images are left, and how many of them have a dark background?
        left = [item for group in pool for item in group]
        dark_left = count_dark(left)
        if name == "test":
            # Aim for half dark, but never take over a third of them: training needs them too
            want_dark = min(0.5, dark_left / 3 / targets[name])
        else:
            want_dark = dark_left / max(len(left), 1)

        chosen = []
        while len(chosen) < targets[name] and pool:
            need_dark = count_dark(chosen) < want_dark * (len(chosen) + 1)
            room = targets[name] - len(chosen)
            fits = [group for group in pool if len(group) <= room]
            if not fits:
                break
            # Take the first group that fits, but prefer one with the background we need
            pick = fits[0]
            for group in fits:
                if group[0]["dark"] == need_dark:
                    pick = group
                    break
            pool.remove(pick)
            chosen += pick
        result[name] = chosen
    return result


def main():
    # 1. Read the images that passed the review
    """Rebuild the data/ folder and print the counts."""
    rejected = load_rejected()
    items = load_candidates(rejected)

    # 2. Start with an empty data/ folder and divide the images over the splits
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
            counts[name, label] = (len(chosen), count_dark(chosen))

    # 3. Unpublished photos go to test only, with their own prefix so they can be reported separately
    mine = []
    for path in sorted(MY_MOON.glob("*")):
        if path.suffix.lower() in PHOTO_TYPES and f"my_moon/{path.name}" not in rejected:
            mine.append(path)
            save(load(path), DATA / "test" / "moon" / f"mine_{path.stem}.jpg")

    # 4. Print how many images ended up where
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

"""Download candidate Moon and potato images into raw/ and log them in sources.csv.

Run from the project root:  python scripts/download_images.py
Safe to rerun: files that already exist are skipped.
"""

import csv
import html
import io
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps

RAW = Path("raw")
SOURCES = Path("sources.csv")
FIELDS = ["file", "class", "source", "title", "author", "license",
          "license_url", "page_url", "image_url", "changes"]
MAX_SIDE = 1000      # images are shrunk to this size
MIN_CROP = 150       # skip Open Images crops smaller than this (pixels)
MAX_PER_AUTHOR = 8   # stops one photographer dominating the dataset

# Wikimedia Commons categories, with the most candidates to take from each
COMMONS = {
    "moon": {"Full moon": 130, "Full moon and clouds": 60, "Full moon rising": 40,
             "Full moon at dawn": 20, "Full moon at dusk": 9, "Supermoon": 50,
             "Blood moon": 15, "Moon in daytime": 70,
             "Waxing crescent moon": 40, "Waning crescent moon": 25, "Half moon": 25,
             "Waxing gibbous moon": 30, "Waning gibbous moon": 20},
    "potato": {"Potatoes": 115, "Potatoes on gray background": 25,
               "Potatoes on white background": 10, "Purple potatoes": 25,
               "Russet potatoes": 25, "Baby potatoes": 6, "Blue potato cultivars": 7,
               "České odrůdy brambor s červenou slupkou": 25,
               "České odrůdy brambor se žlutou slupkou": 12,
               "Unusually shaped potatoes": 25, "Conjoined potatoes": 10,
               "Potato textures": 10, "Potato sacks": 25, "Potato baskets": 20,
               "Potato boxes": 15, "Potato storage": 20, "Potato trade": 15,
               "Potato sprouts": 10},
}
NASA_QUERIES = {"full moon": 80, "supermoon": 45, "lunar eclipse": 40}

OI_POTATO = "/m/05vtc"
OI_BOXES = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
}
OI_META = {
    "validation": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
    "train": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
}

session = requests.Session()
session.headers["User-Agent"] = "image-dataset-script/1.0"
random.seed(42)


def get(url, **kwargs):
    """Ask a website for something, politely: with a short pause, and a longer one if the site asks for it.

    Args:
        url: The address.
        **kwargs: Extra options for the request.

    Returns:
        The website's answer. After five failed attempts it gives up with an error.
    """
    pause = 1.5 if "wikimedia.org" in url else 0.3  # Wikimedia has strict limits
    for attempt in range(5):
        time.sleep(pause)
        try:
            r = session.get(url, timeout=60, **kwargs)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503):
            wait = r.headers.get("Retry-After", "")
            time.sleep(int(wait) + 5 if wait.isdigit() else 15 * (attempt + 1))
            continue
        r.raise_for_status()
        return r
    raise requests.RequestException(f"gave up on {url}")


def clean(text):
    """Tidy up a piece of text from a website: remove HTML tags and extra spaces.

    Args:
        text: The text, which may be empty.

    Returns:
        The clean text.
    """
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text or "")).split())


def save(url, path, box=None):
    """Download one image, shrink it and save it as a JPEG.

    Args:
        url: The address of the image.
        path: Where to save it.
        box: Optional part to cut out, as (left, top, right, bottom), each from 0 to 1.

    Returns:
        True if it was saved, False if the cut-out part was too small to be useful.
    """
    img = Image.open(io.BytesIO(get(url).content))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if box:
        w, h = img.size
        img = img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        if min(img.size) < MIN_CROP:
            return False
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(path, quality=92)
    return True


# --- Each function below yields (sources.csv row, crop box or None) -----------

def commons(label):
    """Find openly licensed photos on Wikimedia Commons.

    Args:
        label: "moon" or "potato".

    Yields:
        For each photo, a row for sources.csv, and None because these photos are not cropped.
    """
    seen, per_author = set(), Counter()
    for category, limit in COMMONS[label].items():
        params = {"action": "query", "format": "json", "generator": "categorymembers",
                  "gcmtitle": f"Category:{category}", "gcmtype": "file", "gcmlimit": 50,
                  "prop": "imageinfo", "iiprop": "url|mime|extmetadata", "iiurlwidth": 960}
        pages = []
        while True:
            data = get("https://commons.wikimedia.org/w/api.php", params=params).json()
            pages += data.get("query", {}).get("pages", {}).values()
            if "continue" not in data:
                break
            params.update(data["continue"])
        random.shuffle(pages)
        taken = 0
        for page in pages:
            info = (page.get("imageinfo") or [None])[0]
            if taken >= limit:
                break
            if not info or page["pageid"] in seen or info["mime"] not in ("image/jpeg", "image/png"):
                continue
            meta = {k: clean(str(v["value"])) for k, v in info["extmetadata"].items()}
            lic = meta.get("LicenseShortName", "")
            if not re.match(r"(CC0|Public domain|CC BY(-SA)? \d)", lic, re.I):
                continue
            author = meta.get("Artist") or "Unknown"
            if author != "Unknown" and per_author[author] >= MAX_PER_AUTHOR:
                continue
            per_author[author] += 1
            seen.add(page["pageid"])
            taken += 1
            yield {"file": f"{label}/commons_{page['pageid']}.jpg", "class": label,
                   "source": "Wikimedia Commons", "title": page["title"], "author": author,
                   "license": lic, "license_url": meta.get("LicenseUrl", ""),
                   "page_url": info["descriptionurl"], "image_url": info["thumburl"],
                   "changes": "resized"}, None


def nasa():
    """Find Moon photos in the NASA Image Library, skipping photos that mention someone else's copyright.

    Yields:
        For each photo, a row for sources.csv, and None because these photos are not cropped.
    """
    seen = set()
    for query, limit in NASA_QUERIES.items():
        data = get("https://images-api.nasa.gov/search",
                   params={"q": query, "media_type": "image", "page_size": 100}).json()
        taken = 0
        for item in data["collection"]["items"]:
            d = item["data"][0]
            credit = " ".join(str(d.get(k, "")) for k in
                              ("description", "photographer", "secondary_creator", "title"))
            if taken >= limit:
                break
            if d["nasa_id"] in seen or re.search(r"copyright|©|\(c\)|courtesy|all rights", credit, re.I):
                continue
            links = [x for x in item.get("links", []) if x["href"].lower().endswith(".jpg")]
            if not links:
                continue
            # Smallest version that is at least 800 px wide, or the biggest there is
            links.sort(key=lambda x: x.get("width") or 0)
            link = next((x for x in links if (x.get("width") or 0) >= 800), links[-1])
            seen.add(d["nasa_id"])
            taken += 1
            safe_id = re.sub(r"\W+", "_", d["nasa_id"])
            author = d.get("photographer") or d.get("secondary_creator") or f"NASA {d.get('center', '')}"
            yield {"file": f"moon/nasa_{safe_id}.jpg", "class": "moon", "source": "NASA Image Library",
                   "title": clean(d["title"]), "author": clean(author),
                   "license": "Public domain (NASA)",
                   "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
                   "page_url": f"https://images.nasa.gov/details/{d['nasa_id']}",
                   "image_url": link["href"].replace(" ", "%20"), "changes": "resized"}, None


def stream_rows(url, keep):
    """Read a huge online table piece by piece, keeping only the rows we need.

    Args:
        url: The address of the table (a CSV file).
        keep: A function that says True for the lines to keep.

    Returns:
        The kept rows, each as a dictionary.
    """
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        lines = r.iter_lines(chunk_size=1 << 20)  # bytes: faster for multi-GB files
        header = next(lines)
        kept = [header] + [line for line in lines if keep(line)]
        return list(csv.DictReader(line.decode("utf-8") for line in kept))


def open_images(split):
    """Find potato photos in the Open Images collection, where people have drawn boxes around objects.

    Args:
        split: Which part of the collection to search: "validation", "test" or "train".

    Yields:
        For each photo, a row for sources.csv, and the largest potato box to crop to.
    """
    best = {}
    for b in stream_rows(OI_BOXES[split], lambda line: f",{OI_POTATO},".encode() in line):
        if b["IsDepiction"] == "1":  # a drawing, not a real potato
            continue
        box = tuple(float(b[k]) for k in ("XMin", "YMin", "XMax", "YMax"))
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area > best.get(b["ImageID"], (0, None))[0]:
            best[b["ImageID"]] = (area, box)
    for m in stream_rows(OI_META[split], lambda line: line.split(b",", 1)[0].decode() in best):
        box = best[m["ImageID"]][1]
        yield {"file": f"potato/oi_{m['ImageID']}.jpg", "class": "potato", "source": "Open Images",
               "title": m["Title"], "author": m["Author"] or "Unknown", "license": "CC BY 2.0",
               "license_url": m["License"], "page_url": m["OriginalLandingURL"],
               "image_url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{m['ImageID']}.jpg",
               "changes": "cropped to box x0={:.3f} y0={:.3f} x1={:.3f} y1={:.3f}, resized".format(*box)}, box


def read_sources():
    """Read the list of photos downloaded so far.

    Returns:
        A dictionary with one row per file name. It is empty if sources.csv does not exist yet.
    """
    if not SOURCES.exists():
        return {}
    with SOURCES.open(newline="", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def main():
    """Run the download jobs one by one and update sources.csv after each."""
    rows = read_sources()
    jobs = {"commons-moon": lambda: commons("moon"), "commons-potato": lambda: commons("potato"),
            "nasa": nasa, "oi-validation": lambda: open_images("validation"),
            "oi-test": lambda: open_images("test"), "oi-train": lambda: open_images("train")}
    # Optionally name jobs on the command line, e.g. "python scripts/download_images.py nasa"
    for name in sys.argv[1:] or jobs:
        def fetch(job):
            """Download one image, unless we already have it.

            Args:
                job: The row for sources.csv, and the box to crop to (or None).

            Returns:
                "new", "failed" or "skipped".
            """
            row, box = job
            path = RAW / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                rows.setdefault(row["file"], row)
                return "skipped"
            try:
                if not save(row["image_url"], path, box):
                    return "skipped"
            except (requests.RequestException, OSError) as e:
                print(f"  failed: {row['file']}: {e}")
                return "failed"
            rows[row["file"]] = row
            return "new"

        # Open Images is built for bulk downloads; the other sites get one request at a time
        with ThreadPoolExecutor(8 if name.startswith("oi-") else 1) as pool:
            results = Counter(pool.map(fetch, jobs[name]()))
        # Save the log after every job, keeping rows another running job has added
        rows = read_sources() | rows
        with SOURCES.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))
        print(f"{name}: {results['new']} new, {results['failed']} failed", flush=True)


if __name__ == "__main__":
    main()

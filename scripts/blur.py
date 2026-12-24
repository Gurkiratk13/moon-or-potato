"""Blur score for the demo: variance of the Laplacian, measured on the subject of the photo.

It is separate from the Moon/potato model and never affects its predictions.
On the whole image the score fails for moon photos: a sharp but small moon in a black sky
scores as low as a smeared one. So the brightest area is cropped, resized to a standard size
and stretched to full contrast first.
"""

import numpy as np
from PIL import Image, ImageFilter, ImageOps

VERY_BLURRY = 100   # chosen by eye from 114 unpublished Moon photos, see the README
SIZE = 256          # longest side of the subject when it is measured


def crop_subject(grey):
    # Work on a small, slightly smoothed copy: faster, and single bright dots matter less
    """Cut out the bright part of the image (usually the Moon), plus a small margin.

    Args:
        grey: A greyscale image.

    Returns:
        A smaller greyscale image that contains only the subject.
    """
    small = grey.copy()
    small.thumbnail((400, 400))
    pixels = np.asarray(small.filter(ImageFilter.BoxBlur(1)), dtype=np.float32)

    # "Bright" means brighter than halfway between the darkest and the brightest pixel
    halfway = (pixels.min() + pixels.max()) / 2
    ys, xs = np.where(pixels >= halfway)

    # The edges of the bright area, ignoring a few stray bright pixels (1% on each side)
    left, right = np.percentile(xs, [1, 99])
    top, bottom = np.percentile(ys, [1, 99])
    margin = 0.08 * max(right - left, bottom - top) + 2

    # Convert the edges back to positions in the full-size image, and stay inside it
    scale = grey.width / small.width
    x0 = max(0, int((left - margin) * scale))
    y0 = max(0, int((top - margin) * scale))
    x1 = min(grey.width, int((right + margin) * scale))
    y1 = min(grey.height, int((bottom + margin) * scale))
    return grey.crop((x0, y0, x1, y1))


def blur_score(path):
    # 1. Open the photo upright and in greyscale, and cut out the subject
    """Measure how sharp a photo is.

    Args:
        path: The photo file.

    Returns:
        A number. Lower means blurrier. Below VERY_BLURRY counts as very blurry.
    """
    grey = ImageOps.exif_transpose(Image.open(path)).convert("L")
    subject = crop_subject(grey)

    # 2. Bring every subject to the same size and full contrast, so scores can be compared
    scale = SIZE / max(subject.size)
    new_size = [max(8, round(side * scale)) for side in subject.size]
    subject = subject.resize(new_size, Image.Resampling.LANCZOS)
    pixels = np.asarray(ImageOps.autocontrast(subject, cutoff=0.5), dtype=np.float32)

    # 3. The Laplacian: how much each pixel differs from its four neighbours
    middle = pixels[1:-1, 1:-1]
    above, below = pixels[:-2, 1:-1], pixels[2:, 1:-1]
    left, right = pixels[1:-1, :-2], pixels[1:-1, 2:]
    laplacian = above + below + left + right - 4 * middle

    # 4. Sharp photos have many big differences, so their variance (spread) is high
    return float(laplacian.var())

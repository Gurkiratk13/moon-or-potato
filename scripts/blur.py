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
    """Crop to the bright part of a greyscale image, plus a small margin."""
    small = grey.copy()
    small.thumbnail((400, 400))
    px = np.asarray(small.filter(ImageFilter.BoxBlur(1)), dtype=np.float32)
    ys, xs = np.where(px >= (px.min() + px.max()) / 2)
    left, right = np.percentile(xs, [1, 99])       # ignore a few stray bright pixels
    top, bottom = np.percentile(ys, [1, 99])
    margin = 0.08 * max(right - left, bottom - top) + 2
    scale = grey.width / small.width
    return grey.crop((max(0, int((left - margin) * scale)), max(0, int((top - margin) * scale)),
                      min(grey.width, int((right + margin) * scale)),
                      min(grey.height, int((bottom + margin) * scale))))


def blur_score(path):
    """Variance of the Laplacian of the subject. Lower means blurrier."""
    grey = ImageOps.exif_transpose(Image.open(path)).convert("L")
    subject = crop_subject(grey)
    scale = SIZE / max(subject.size)
    subject = subject.resize([max(8, round(s * scale)) for s in subject.size], Image.Resampling.LANCZOS)
    px = np.asarray(ImageOps.autocontrast(subject, cutoff=0.5), dtype=np.float32)
    # Laplacian: how much each pixel differs from its four neighbours
    laplacian = px[:-2, 1:-1] + px[2:, 1:-1] + px[1:-1, :-2] + px[1:-1, 2:] - 4 * px[1:-1, 1:-1]
    return float(laplacian.var())

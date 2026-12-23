"""Image changes that stop the model from learning 'dark background means Moon'."""

import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter
from torchvision.transforms import v2

from organize_data import is_dark

SIZE = 256
NIGHT = [(0, 0, 0), (6, 6, 8), (12, 12, 14), (4, 8, 26), (10, 16, 40), (24, 22, 24)]
SKIES = [((70, 130, 200), (150, 190, 225)), ((110, 160, 210), (170, 200, 220)),  # blue
         ((130, 135, 145), (170, 172, 178)),                                      # grey
         ((90, 90, 140), (225, 150, 120))]                                        # dusk

colour = v2.Compose([v2.ColorJitter(0.4, 0.4, 0.4, 0.05), v2.RandomGrayscale(0.15)])


def potato_on_dark(img, rng):
    """Shrink a potato photo, cut it out with a soft oval and put it on a dark background."""
    scale = rng.uniform(0.3, 0.9) * SIZE / max(img.size)
    img = img.resize([max(8, round(s * scale)) for s in img.size])
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    blur = max(1, min(w, h) * 0.03)
    ImageDraw.Draw(mask).ellipse((2 * blur, 2 * blur, w - 2 * blur, h - 2 * blur), fill=255)
    canvas = Image.new("RGB", (SIZE, SIZE), rng.choice(NIGHT))
    canvas.paste(img, (rng.randint(0, SIZE - w), rng.randint(0, SIZE - h)),
                 mask.filter(ImageFilter.GaussianBlur(blur)))
    return canvas


def moon_on_sky(img, rng):
    """Add sky light to a dark moon photo, which is how a real daytime moon looks."""
    top, bottom = rng.choice(SKIES)
    strength = rng.uniform(0.7, 1.1)
    column = Image.new("RGB", (1, 2))
    column.putdata([tuple(min(255, round(c * strength)) for c in rgb) for rgb in (top, bottom)])
    return ImageChops.screen(img, column.resize(img.size, Image.Resampling.BILINEAR))


def swap_background(img, label, rng):
    """Potatoes go onto dark, dark moons onto a bright sky. Other images are unchanged."""
    if label == "potato":
        return potato_on_dark(img, rng)
    return moon_on_sky(img, rng) if is_dark(img) else img


def random_geometry(img, rng):
    """Random flips, rotation and zoom. Gaps are filled with the image's own edge colour."""
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    img = img.resize((SIZE, SIZE))
    edge = img.resize((16, 16)).getpixel((0, 0))
    angle, zoom = math.radians(rng.uniform(-30, 30)), rng.uniform(0.75, 1.15)
    cos, sin, c = math.cos(angle) / zoom, math.sin(angle) / zoom, SIZE / 2
    return img.transform((SIZE, SIZE), Image.Transform.AFFINE,
                         (cos, sin, c - c * cos - c * sin, -sin, cos, c + c * sin - c * cos),
                         Image.Resampling.BILINEAR, fillcolor=edge)


def augment(img, label, background=True, rng=random):
    """All the random changes made to one training image."""
    if background and rng.random() < (0.5 if label == "potato" else 0.4):
        img = swap_background(img, label, rng)
    return colour(random_geometry(img, rng))

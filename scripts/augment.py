"""Image changes that stop the model from learning 'dark background means Moon'."""

import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter
from torchvision.transforms import v2

from organize_data import is_dark

SIZE = 256   # training images are made this big (pixels)

# Colours are (red, green, blue), from 0 to 255
NIGHT = [(0, 0, 0), (6, 6, 8), (12, 12, 14), (4, 8, 26), (10, 16, 40), (24, 22, 24)]
SKIES = [((70, 130, 200), (150, 190, 225)), ((110, 160, 210), (170, 200, 220)),  # blue
         ((130, 135, 145), (170, 172, 178)),                                      # grey
         ((90, 90, 140), (225, 150, 120))]                                        # dusk

# Random small changes in brightness, contrast and colour, and sometimes greyscale
colour = v2.Compose([v2.ColorJitter(0.4, 0.4, 0.4, 0.05), v2.RandomGrayscale(0.15)])


def potato_on_dark(img, rng):
    """Cut a potato out with a soft oval and put it on a dark background.

    Args:
        img: The potato photo.
        rng: The random number generator, which picks the size, place and background.

    Returns:
        A new SIZE x SIZE image.
    """
    # Make the potato smaller, by a random amount
    scale = rng.uniform(0.3, 0.9) * SIZE / max(img.size)
    img = img.resize([max(8, round(s * scale)) for s in img.size])
    w, h = img.size

    # The mask says what to keep: white (255) is kept, black (0) is hidden
    mask = Image.new("L", (w, h), 0)
    blur = max(1, min(w, h) * 0.03)
    ImageDraw.Draw(mask).ellipse((2 * blur, 2 * blur, w - 2 * blur, h - 2 * blur), fill=255)
    soft_mask = mask.filter(ImageFilter.GaussianBlur(blur))

    # Paste the potato somewhere on a dark background
    canvas = Image.new("RGB", (SIZE, SIZE), rng.choice(NIGHT))
    position = (rng.randint(0, SIZE - w), rng.randint(0, SIZE - h))
    canvas.paste(img, position, soft_mask)
    return canvas


def moon_on_sky(img, rng):
    """Add sky light to a dark Moon photo, which is how a real daytime Moon looks.

    Args:
        img: The Moon photo.
        rng: The random number generator, which picks the sky colour and its strength.

    Returns:
        The Moon in front of a bright sky.
    """
    top, bottom = rng.choice(SKIES)
    strength = rng.uniform(0.7, 1.1)
    top = tuple(min(255, round(c * strength)) for c in top)
    bottom = tuple(min(255, round(c * strength)) for c in bottom)

    # Two pixels stretched to the full size become a smooth sky, from the top to the bottom colour
    column = Image.new("RGB", (1, 2))
    column.putdata([top, bottom])
    sky = column.resize(img.size, Image.Resampling.BILINEAR)
    return ImageChops.screen(img, sky)   # "screen" adds light: dark areas take the sky colour


def swap_background(img, label, rng):
    """Give an image the opposite background. Moons that are already on a bright sky stay as they are.

    Args:
        img: The image to change.
        label: "moon" or "potato".
        rng: The random number generator.

    Returns:
        The changed image.
    """
    if label == "potato":
        return potato_on_dark(img, rng)
    if is_dark(img):
        return moon_on_sky(img, rng)
    return img


def random_geometry(img, rng):
    """Flip, rotate and zoom an image by random amounts. Gaps get the image's own edge colour.

    Args:
        img: The image to change.
        rng: The random number generator.

    Returns:
        A new SIZE x SIZE image.
    """
    # Flip left-right and upside down, each half of the time
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    img = img.resize((SIZE, SIZE))
    edge = img.resize((16, 16)).getpixel((0, 0))

    # Rotate and zoom around the centre c. The six numbers below are the standard formula for that
    angle = math.radians(rng.uniform(-30, 30))
    zoom = rng.uniform(0.75, 1.15)
    cos = math.cos(angle) / zoom
    sin = math.sin(angle) / zoom
    c = SIZE / 2
    return img.transform((SIZE, SIZE), Image.Transform.AFFINE,
                         (cos, sin, c - c * cos - c * sin, -sin, cos, c + c * sin - c * cos),
                         Image.Resampling.BILINEAR, fillcolor=edge)


def augment(img, label, background=True, rng=random):
    """Make all the random changes to one training image, so the model never sees exactly the same one twice.

    Args:
        img: The training image.
        label: "moon" or "potato".
        background: False to leave the backgrounds alone (used for the comparison model).
        rng: The random number generator.

    Returns:
        The changed image.
    """
    chance = 0.5 if label == "potato" else 0.4
    if background and rng.random() < chance:
        img = swap_background(img, label, rng)
    img = random_geometry(img, rng)
    return colour(img)

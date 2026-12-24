// Image preparation that copies the Python pipeline. Browsers resize differently from Pillow,
// so the resizing here follows Pillow's own method, including its rounding.

/** An image as a long list of numbers: the colour values of every pixel, row by row. */
export interface Pixels {
  width: number;
  height: number;
  channels: number; // 3 = RGB, 1 = grey
  data: Uint8ClampedArray;
}

const STRIP = 512; // rows read at a time, because iPhones cannot use one canvas for a very large photo

/**
 * Open an image file and read its pixels.
 *
 * @param file The file the visitor chose.
 * @returns The pixels: upright and in colour.
 * @throws If the file is not an image the browser can read.
 */
export async function decode(file: Blob): Promise<Pixels> {
  // Pillow ignores colour profiles, so the browser must not apply them either
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const { width, height } = bitmap;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = Math.min(STRIP, height);
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.globalCompositeOperation = "copy"; // replace the previous strip, also where it is transparent

  // The canvas gives 4 numbers per pixel: red, green, blue and transparency. We keep the first three
  const data = new Uint8ClampedArray(width * height * 3);
  for (let top = 0, j = 0; top < height; top += STRIP) {
    const rows = Math.min(STRIP, height - top);
    context.drawImage(bitmap, 0, -top);
    const rgba = context.getImageData(0, 0, width, rows).data;
    for (let i = 0; i < rgba.length; i += 4) {
      data[j++] = rgba[i];
      data[j++] = rgba[i + 1];
      data[j++] = rgba[i + 2];
    }
  }
  bitmap.close();
  return { width, height, channels: 3, data };
}

/**
 * Turn a colour image into greyscale, like Pillow's convert("L").
 * Green counts most and blue least, because that is how bright they look to our eyes.
 *
 * @param img A colour image.
 * @returns The same image in shades of grey.
 */
export function toGrey({ width, height, data }: Pixels): Pixels {
  const grey = new Uint8ClampedArray(width * height);
  for (let i = 0, j = 0; i < grey.length; i++, j += 3) {
    grey[i] = (data[j] * 19595 + data[j + 1] * 38470 + data[j + 2] * 7471 + 0x8000) >> 16;
  }
  return { width, height, channels: 1, data: grey };
}

/** A resizing method: how much each nearby pixel counts towards a new pixel. */
interface Filter {
  support: number; // how many pixels away still count
  weight: (x: number) => number; // how much a pixel at distance x counts
}

/** A wave that fades out with distance. The Lanczos method is built from it. */
const sinc = (x: number) => (x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI));

/** Simple and fast: the closer a pixel, the more it counts. */
export const BILINEAR: Filter = { support: 1, weight: (x) => Math.max(0, 1 - Math.abs(x)) };
/** Smoother than bilinear. Pillow's thumbnail() uses it. */
export const BICUBIC: Filter = {
  support: 2,
  weight: (x) => {
    x = Math.abs(x);
    if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
    if (x < 2) return ((x - 5) * x + 8) * x * -0.5 + 2;
    return 0;
  },
};
/** The sharpest of the three. */
export const LANCZOS: Filter = { support: 3, weight: (x) => (x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0) };

const ONE = 1 << 22; // Pillow stores the weights as whole numbers with 22 fractional bits

/**
 * Resize an image in one direction only: its width or its height.
 *
 * @param img The image.
 * @param size The new width or height.
 * @param span How many pixels of the old image are covered.
 * @param filter The resizing method.
 * @param horizontal True to change the width, false to change the height.
 * @returns The resized image.
 */
function resample(img: Pixels, size: number, span: number, filter: Filter, horizontal: boolean): Pixels {
  const { channels, data } = img;
  const inSize = horizontal ? img.width : img.height;
  const width = horizontal ? size : img.width;
  const height = horizontal ? img.height : size;
  const out = new Uint8ClampedArray(width * height * channels);
  const step = horizontal ? channels : img.width * channels; // distance between neighbouring input pixels
  const scale = span / size;
  const filterScale = Math.max(scale, 1);
  const support = filter.support * filterScale;

  for (let o = 0; o < size; o++) {
    // Which old pixels contribute to new pixel number o, and how much does each count?
    const centre = (o + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - support + 0.5));
    const count = Math.min(inSize, Math.trunc(centre + support + 0.5)) - first;
    const exact = Array.from({ length: count }, (_, i) => filter.weight((i + first - centre + 0.5) / filterScale));
    const total = exact.reduce((a, b) => a + b, 0);
    const weights = exact.map((w) => Math.trunc((w / total) * ONE + (w < 0 ? -0.5 : 0.5)));


    // Add them up for every line and every colour
    const lines = horizontal ? height : width;
    for (let line = 0; line < lines; line++) {
      const from = (horizontal ? line * img.width + first : first * img.width + line) * channels;
      const to = (horizontal ? line * width + o : o * width + line) * channels;
      for (let c = 0; c < channels; c++) {
        let sum = ONE / 2;
        for (let i = 0, at = from + c; i < count; i++, at += step) sum += data[at] * weights[i];
        out[to + c] = Math.floor(sum / ONE);
      }
    }
  }
  return { width, height, channels, data: out };
}

/**
 * Make a very large image smaller by averaging whole blocks of pixels, like Pillow's reduce().
 *
 * @param img The image.
 * @param fx The width of a block.
 * @param fy The height of a block.
 * @returns An image fx times narrower and fy times lower.
 */
function reduce(img: Pixels, fx: number, fy: number): Pixels {
  const { channels, data } = img;
  const width = Math.ceil(img.width / fx);
  const height = Math.ceil(img.height / fy);
  const out = new Uint8ClampedArray(width * height * channels);
  for (let y = 0; y < height; y++) {
    const y1 = Math.min(img.height, (y + 1) * fy);
    for (let x = 0; x < width; x++) {
      const x1 = Math.min(img.width, (x + 1) * fx);
      const count = (y1 - y * fy) * (x1 - x * fx);
      for (let c = 0; c < channels; c++) {
        let sum = Math.trunc(count / 2);
        for (let yy = y * fy; yy < y1; yy++) {
          for (let xx = x * fx; xx < x1; xx++) sum += data[(yy * img.width + xx) * channels + c];
        }
        out[(y * width + x) * channels + c] = Math.floor(sum / count);
      }
    }
  }
  return { width, height, channels, data: out };
}

/**
 * Resize an image, like Pillow's resize().
 *
 * @param img The image.
 * @param width The new width.
 * @param height The new height.
 * @param filter The resizing method.
 * @param gap If set, very large images are first reduced in whole blocks, as thumbnail() does.
 * @returns The resized image.
 */
export function resize(img: Pixels, width: number, height: number, filter: Filter, gap = 0): Pixels {
  let spanX = img.width;
  let spanY = img.height;
  if (gap) {
    const fx = Math.trunc(img.width / width / gap) || 1;
    const fy = Math.trunc(img.height / height / gap) || 1;
    if (fx > 1 || fy > 1) {
      img = reduce(img, fx, fy);
      spanX /= fx;
      spanY /= fy;
    }
  }
  if (width !== img.width || spanX !== img.width) img = resample(img, width, spanX, filter, true);
  if (height !== img.height || spanY !== img.height) img = resample(img, height, spanY, filter, false);
  return img;
}

/**
 * Shrink an image to fit in a square without changing its shape, like Pillow's thumbnail().
 * Smaller images stay as they are.
 *
 * @param img The image.
 * @param max The longest side allowed.
 * @returns The image, at most max pixels wide and high.
 */
export function thumbnail(img: Pixels, max: number): Pixels {
  const { width, height } = img;
  if (width <= max && height <= max) return img;
  const aspect = width / height;
  // Of the two whole numbers around n, take the one that keeps the shape best
  const closest = (n: number, error: (n: number) => number) => {
    const [low, high] = [Math.floor(n), Math.ceil(n)];
    return Math.max(1, error(high) < error(low) ? high : low);
  };
  if (aspect <= 1) {
    const newWidth = closest(max * aspect, (n) => Math.abs(aspect - n / max));
    return resize(img, newWidth, max, BICUBIC, 2);
  }
  const newHeight = closest(max / aspect, (n) => (n === 0 ? 0 : Math.abs(aspect - max / n)));
  return resize(img, max, newHeight, BICUBIC, 2);
}

// The blur score from scripts/blur.py: variance of the Laplacian, measured on the subject only.

import { LANCZOS, resize, thumbnail, toGrey, type Pixels } from "./image";

const SIZE = 256; // longest side of the subject when it is measured

/**
 * Smooth an image a little: every pixel becomes the average of 3 x 3 pixels, like Pillow's BoxBlur(1).
 *
 * @param img A greyscale image.
 * @returns The smoothed image.
 */
function boxBlur(img: Pixels): Pixels {
  // One pass averages three pixels in one direction. Doing both directions gives 3 x 3
  const pass = (from: Uint8ClampedArray, horizontal: boolean) => {
    const out = new Uint8ClampedArray(from.length);
    for (let y = 0; y < img.height; y++) {
      for (let x = 0; x < img.width; x++) {
        const i = y * img.width + x;
        const [at, last, step] = horizontal ? [x, img.width - 1, 1] : [y, img.height - 1, img.width];
        const sum = from[at > 0 ? i - step : i] + from[i] + from[at < last ? i + step : i];
        out[i] = Math.round(sum / 3);
      }
    }
    return out;
  };
  const sideways = pass(img.data, true);
  const both = pass(sideways, false);
  return { ...img, data: both };
}

/**
 * Find the value that p percent of the numbers stay below, like numpy's percentile().
 *
 * @param counts How often each number occurs: counts[5] says how many fives there are.
 * @param total How many numbers there are altogether.
 * @param p The percentage, from 0 to 100.
 * @returns The value at that point.
 */
function percentile(counts: number[], total: number, p: number): number {
  const valueAt = (rank: number) => {
    let seen = 0;
    return counts.findIndex((n) => (seen += n) > rank);
  };
  const rank = (p / 100) * (total - 1);
  const low = valueAt(Math.floor(rank));
  const high = valueAt(Math.ceil(rank));
  return low + (high - low) * (rank - Math.floor(rank));
}

/**
 * Cut out the bright part of the image (usually the Moon), plus a small margin.
 *
 * @param grey A greyscale image.
 * @returns A smaller image that contains only the subject.
 */
function cropSubject(grey: Pixels): Pixels {
  // Work on a small, smoothed copy, and find its darkest and brightest pixel
  const small = boxBlur(thumbnail(grey, 400));
  let min = 255;
  let max = 0;
  for (const v of small.data) {
    if (v < min) min = v;
    if (v > max) max = v;
  }

  // Count the bright pixels in every column (xs) and every row (ys)
  const xs = new Array<number>(small.width).fill(0);
  const ys = new Array<number>(small.height).fill(0);
  let total = 0;
  small.data.forEach((v, i) => {
    if (v >= (min + max) / 2) {
      xs[i % small.width]++;
      ys[Math.floor(i / small.width)]++;
      total++;
    }
  });

  // The edges of the bright area, ignoring a few stray bright pixels (1% on each side)
  const left = percentile(xs, total, 1);
  const right = percentile(xs, total, 99);
  const top = percentile(ys, total, 1);
  const bottom = percentile(ys, total, 99);
  const margin = 0.08 * Math.max(right - left, bottom - top) + 2;

  // Convert the edges back to positions in the full-size image, and stay inside it
  const scale = grey.width / small.width;
  const x0 = Math.max(0, Math.trunc((left - margin) * scale));
  const y0 = Math.max(0, Math.trunc((top - margin) * scale));
  const x1 = Math.min(grey.width, Math.trunc((right + margin) * scale));
  const y1 = Math.min(grey.height, Math.trunc((bottom + margin) * scale));

  // Copy that part, row by row
  const data = new Uint8ClampedArray((x1 - x0) * (y1 - y0));
  for (let y = y0; y < y1; y++) {
    data.set(grey.data.subarray(y * grey.width + x0, y * grey.width + x1), (y - y0) * (x1 - x0));
  }
  return { width: x1 - x0, height: y1 - y0, channels: 1, data };
}

/**
 * Stretch an image to full contrast, like Pillow's autocontrast(cutoff=0.5).
 * The darkest and brightest 0.5% of the pixels are ignored.
 *
 * @param img A greyscale image.
 * @returns The image, running from black to white.
 */
function autocontrast(img: Pixels): Pixels {
  const counts = new Array<number>(256).fill(0);
  for (const v of img.data) counts[v]++;
  // Walk through the grey levels until 0.5% of the pixels have been passed
  const firstLevel = (levels: number[]) => {
    let cut = Math.floor((img.data.length * 0.5) / 100);
    return levels.find((v) => (cut -= counts[v]) < 0)!;
  };
  const levels = counts.map((_, i) => i);
  const low = firstLevel(levels);
  const high = firstLevel(levels.toReversed());
  if (high <= low) return img;
  const scale = 255 / (high - low);
  return { ...img, data: img.data.map((v) => Math.trunc(v * scale - low * scale)) };
}

/**
 * Round a number the way Python does: a half goes to the nearest even number, so 2.5 becomes 2.
 *
 * @param n The number to round.
 * @returns A whole number.
 */
const pyRound = (n: number) => (n % 1 === 0.5 ? 2 * Math.round(n / 2) : Math.round(n));

/**
 * Measure how sharp a photo is.
 *
 * @param img The photo.
 * @returns A number. Lower means blurrier.
 */
export function blurScore(img: Pixels): number {
  // Cut out the subject and bring it to a standard size, so scores can be compared
  const subject = cropSubject(toGrey(img));
  const scale = SIZE / Math.max(subject.width, subject.height);
  const side = (n: number) => Math.max(8, pyRound(n * scale));
  const resized = resize(subject, side(subject.width), side(subject.height), LANCZOS);
  const { width, height, data } = autocontrast(resized);

  // Laplacian: how much each pixel differs from its four neighbours
  let sum = 0;
  let squares = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const laplacian = data[i - width] + data[i + width] + data[i - 1] + data[i + 1] - 4 * data[i];
      sum += laplacian;
      squares += laplacian * laplacian;
    }
  }

  // Sharp photos have many big differences, so their variance (spread) is high
  const n = (width - 2) * (height - 2);
  const average = sum / n;
  return squares / n - average ** 2;
}

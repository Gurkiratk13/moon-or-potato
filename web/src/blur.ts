// The blur score from scripts/blur.py: variance of the Laplacian, measured on the subject only.

import { LANCZOS, resize, thumbnail, toGrey, type Pixels } from "./image";

const SIZE = 256; // longest side of the subject when it is measured

/** Pillow's BoxBlur(1): the average of 3 x 3 pixels. */
function boxBlur(img: Pixels): Pixels {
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
  return { ...img, data: pass(pass(img.data, true), false) };
}

/** numpy's percentile, for whole numbers counted in a histogram. */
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

/** Crop to the bright part of the image, plus a small margin. */
function cropSubject(grey: Pixels): Pixels {
  const small = boxBlur(thumbnail(grey, 400));
  let min = 255;
  let max = 0;
  for (const v of small.data) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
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
  const [left, right] = [percentile(xs, total, 1), percentile(xs, total, 99)];
  const [top, bottom] = [percentile(ys, total, 1), percentile(ys, total, 99)];
  const margin = 0.08 * Math.max(right - left, bottom - top) + 2;
  const scale = grey.width / small.width;
  const x0 = Math.max(0, Math.trunc((left - margin) * scale));
  const y0 = Math.max(0, Math.trunc((top - margin) * scale));
  const x1 = Math.min(grey.width, Math.trunc((right + margin) * scale));
  const y1 = Math.min(grey.height, Math.trunc((bottom + margin) * scale));

  const data = new Uint8ClampedArray((x1 - x0) * (y1 - y0));
  for (let y = y0; y < y1; y++) {
    data.set(grey.data.subarray(y * grey.width + x0, y * grey.width + x1), (y - y0) * (x1 - x0));
  }
  return { width: x1 - x0, height: y1 - y0, channels: 1, data };
}

/** Pillow's autocontrast(cutoff=0.5): stretch to full contrast, ignoring 0.5% at each end. */
function autocontrast(img: Pixels): Pixels {
  const counts = new Array<number>(256).fill(0);
  for (const v of img.data) counts[v]++;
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

/** Python's round(): halves go to the even number. */
const pyRound = (n: number) => (n % 1 === 0.5 ? 2 * Math.round(n / 2) : Math.round(n));

/** Lower means blurrier. */
export function blurScore(img: Pixels): number {
  const subject = cropSubject(toGrey(img));
  const scale = SIZE / Math.max(subject.width, subject.height);
  const side = (n: number) => Math.max(8, pyRound(n * scale));
  const { width, height, data } = autocontrast(resize(subject, side(subject.width), side(subject.height), LANCZOS));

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
  const n = (width - 2) * (height - 2);
  return squares / n - (sum / n) ** 2;
}

// Compares the browser with the Python answers saved by scripts/export_web.py.
// Development only, not part of the published site.

import { blurScore } from "./blur";
import { decode } from "./image";
import { loadModel, predictMoon } from "./model";
import settings from "./settings.json";

declare const __PROJECT__: string;
const read = (path: string) => fetch(encodeURI(`/@fs${__PROJECT__}/${path}`));

const answer = (moon: number) =>
  Math.max(moon, 1 - moon) < settings.threshold ? "not sure" : moon >= 0.5 ? "moon" : "potato";

const out = document.querySelector("#out")!;
// Optional: /check.html?part=0&parts=3 checks a third of the photos, to run several tabs side by side
const query = new URLSearchParams(location.search);
const [part, parts] = [Number(query.get("part") ?? 0), Number(query.get("parts") ?? 1)];
const all: { path: string; moon?: number; blur: number }[] = await (await read("results/web_check.json")).json();
const photos = all.filter((_, i) => i % parts === part);
const model = await loadModel();
const worst = { probability: 0, blur: 0 };
let predictions = 0;
const problems: string[] = [];

for (const { path, moon, blur } of photos) {
  const img = await decode(await (await read(path)).blob());
  const score = blurScore(img);
  const blurError = Math.abs(score - blur) / blur;
  worst.blur = Math.max(worst.blur, blurError);
  const sameSide = score < settings.veryBlurry === blur < settings.veryBlurry;
  if (blurError > 0.02 || !sameSide) problems.push(`${path}: blur ${score.toFixed(2)}, Python ${blur.toFixed(2)}`);

  if (moon !== undefined) {
    const p = await predictMoon(model, img);
    predictions++;
    worst.probability = Math.max(worst.probability, Math.abs(p - moon));
    if (Math.abs(p - moon) > 0.01 || answer(p) !== answer(moon)) {
      problems.push(`${path}: Moon ${p.toFixed(4)}, Python ${moon.toFixed(4)}`);
    }
  }
}
out.textContent = [
  problems.length ? "PROBLEMS" : "ALL MATCH",
  `${predictions} predictions, largest probability difference ${worst.probability.toFixed(5)}`,
  `${photos.length} blur scores, largest difference ${(worst.blur * 100).toFixed(2)}%`,
  ...problems,
].join("\n");

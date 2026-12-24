// The trained network, running in the browser.

import * as ort from "onnxruntime-web/wasm";
import { BILINEAR, resize, thumbnail, type Pixels } from "./image";

ort.env.wasm.numThreads = 1; // more threads need special headers that GitHub Pages cannot send

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SIDE = 224;

/** Download the model (about 45 MB, then kept in the browser's cache). */
export const loadModel = () => ort.InferenceSession.create(`${import.meta.env.BASE_URL}model.onnx`);

/** The probability that the photo shows the Moon. The rest is the probability of a potato. */
export async function predictMoon(session: ort.InferenceSession, img: Pixels): Promise<number> {
  // The same steps as in Python: max 1000 px, max 512 px, 224 x 224, normalise
  const { data } = resize(thumbnail(thumbnail(img, 1000), 512), SIDE, SIDE, BILINEAR);
  const input = new Float32Array(3 * SIDE * SIDE);
  for (let i = 0; i < SIDE * SIDE; i++) {
    for (let c = 0; c < 3; c++) input[c * SIDE * SIDE + i] = (data[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  }
  const { logits } = await session.run({ image: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]) });
  const [moon, potato] = logits.data as Float32Array;
  return 1 / (1 + Math.exp(potato - moon)); // softmax for two classes
}

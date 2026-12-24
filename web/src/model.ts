// The trained network, running in the browser.

import * as ort from "onnxruntime-web/wasm";
import { BILINEAR, resize, thumbnail, type Pixels } from "./image";

ort.env.wasm.numThreads = 1; // more threads need special headers that GitHub Pages cannot send

// The average and spread of red, green and blue in the photos ResNet18 first learned from
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SIDE = 224; // the model always looks at 224 x 224 pixels

/**
 * Download the model (about 45 MB, which the browser then normally keeps).
 *
 * @returns The model, ready to answer questions.
 */
export function loadModel(): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(`${import.meta.env.BASE_URL}model.onnx`);
}

/**
 * Ask the model whether a photo shows the Moon.
 *
 * @param session The model from loadModel().
 * @param img The photo.
 * @returns The probability of the Moon, from 0 to 1. The rest is the probability of a potato.
 */
export async function predictMoon(session: ort.InferenceSession, img: Pixels): Promise<number> {
  // Shrink the photo in the same steps as in Python
  const medium = thumbnail(img, 1000);
  const small = thumbnail(medium, 512);
  const { data } = resize(small, SIDE, SIDE, BILINEAR);

  // The model wants all red values first, then all green, then all blue, on its own scale
  const input = new Float32Array(3 * SIDE * SIDE);
  for (let i = 0; i < SIDE * SIDE; i++) {
    for (let c = 0; c < 3; c++) {
      const value = data[i * 3 + c] / 255; // from 0-255 to 0-1
      input[c * SIDE * SIDE + i] = (value - MEAN[c]) / STD[c];
    }
  }

  // Run the model. It gives two scores, which the last line turns into a probability
  const { logits } = await session.run({ image: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]) });
  const [moon, potato] = logits.data as Float32Array;
  return 1 / (1 + Math.exp(potato - moon)); // softmax for two classes
}

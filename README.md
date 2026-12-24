# Moon or Potato?

A funny image classifier: upload a photo, and it decides whether it's the Moon or a
potato, with a confidence score and a dramatic verdict. Built with Python and PyTorch.

**Status:** finished, with a local Gradio demo and a browser version that is not published yet.

## Run the demo

```bash
python app.py     # then open http://127.0.0.1:7860
```

Upload a photo to get the Moon and potato probabilities and a dramatic verdict. Below 80%
confidence it says it is not sure. The demo needs the trained model in `models/`, which is not
in this repository, so build the dataset and train first (see below).

### Blur meter

The demo also shows a blur score, and photos scoring below 100 get an extra line, such as "This
photo is so blurry it has achieved potato status."

![A smeared Moon photo scoring 30 next to a sharp one scoring 505](docs/blurry_moon.jpg)

These are unpublished photos, cropped here for display. The model says Moon for both, with 100% confidence.

- **How it works:** the score is the variance of the Laplacian, which measures how sharply
  brightness changes between neighbouring pixels. Blurry photos have few sharp changes, so they
  score low.
- **Measured on the subject only:** on the whole photo, a small sharp Moon in a black sky scored as
  low as a smeared one. So the bright area is cropped, resized to 256 px and stretched to full
  contrast first.
- **The cutoff** was chosen by eye from 114 unpublished Moon photos. Four score below 100 (30, 46, 65 and
  92), and the next one scores 108. Three of the four are smeared, hazy or doubled. The fourth is
  a very small crescent that turns soft when enlarged.
- **It never affects the answer.** It is separate from the model, which has not changed.
- **Limits:** the score cannot tell blur from a lack of detail. Tiny or overexposed moons and very
  smooth potatoes can also be called very blurry.

### Privacy

It only runs on your own computer. Temporary copies of uploads are deleted after about an hour
while it is running.

> This model believes everything in the universe is either the Moon or a potato. Your cat is one
> of these. It will not be taking questions.

## Browser version

`web/` is a static page (React, TypeScript and Vite) that runs the same model in the browser with
onnxruntime-web. Photos never leave the visitor's device. GitHub Actions builds it and publishes it
on GitHub Pages.

```bash
cd web
npm install
npm run dev       # then open the address it prints
```

The exported model is in this repository, so this works without training. The messages come from
`verdicts.py`, as in the Gradio demo.

To export the model again after training, run `pip install -r requirements-export.txt` and
`python scripts/export_web.py`.

**Does it match Python?** Compared on the 100 validation photos and four test photos already shown in
this README, using Chrome:

| Check | Photos | Same answer | Largest difference |
|---|---|---|---|
| ONNX and PyTorch, both in Python | 104 | 104 | 0.000003 in probability |
| Browser and PyTorch | 104 | 104 | 0.0007 in probability |
| Blur score, browser and Python | 218, including 114 unpublished | 218 on the same side of the cutoff | 1.9% |

`web/check.html` repeats the browser comparison during development. It needs the dataset.

**Limits**
- The first visit downloads about 45 MB for the model and 4 to 15 MB for the runtime. After that the
  browser normally keeps them.
- Only Chrome was compared with Python. Other browsers may decode photos slightly differently.
- Transparent images can get a different blur score than in Python.
- 16-bit greyscale images work here, but the Gradio demo turns them white and answers wrongly.

## Build the dataset

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_images.py   # slow: Wikimedia limits download speed
python scripts/organize_data.py     # builds data/ and prints the counts
```

Unpublished Moon photos go in `raw/my_moon/`. They are only ever used in the test set.

The online collections change over time, so a fresh download may include new images.
Check those by eye and add bad ones to `rejected.txt`.

## Train and inspect the model

```bash
python scripts/train.py                       # saves models/moon_or_potato.pt
python scripts/train.py --no-background-aug   # comparison model
python scripts/gradcam.py                     # heatmaps of validation images, in results/
python scripts/gradcam.py --test              # heatmaps of every test image, in results/
python scripts/gradcam.py --readme            # the two figures below (needs the comparison model)
python scripts/evaluate.py --split val        # full report on the validation set
```

The model is a ResNet18 pretrained on ImageNet and fine-tuned on the training images.
It uses the Mac GPU (`mps`) when available. Below 80% confidence it answers "not sure".

## Final test results

The test set was used once, with the model and the 80% threshold fixed beforehand.
**193 of 194 images were correct.** Full report: [TEST_RESULTS.md](TEST_RESULTS.md).

| Truth | said Moon | said potato | not sure | Recall | 95% range |
|---|---|---|---|---|---|
| Open-licence moons (30) | 29 | 1 | 0 | 96.7% | 83% to 99% |
| Unpublished Moon photos (114) | 114 | 0 | 0 | 100% | 97% to 100% |
| Potatoes (50) | 0 | 50 | 0 | 100% | 93% to 100% |

| Class | Precision | Recall |
|---|---|---|
| Moon | 100% (143/143) | 99.3% (143/144) |
| Potato | 98.0% (50/51) | 100% (50/50) |

- **The one mistake** is a faint daytime Moon beside a large wall of brown, rounded rocks. The
  model said potato with 99% confidence, so the "not sure" threshold did not catch it.
- **Backgrounds:** the model got all 9 potatoes on dark backgrounds right, and 16 of 17 moons
  on bright ones. A rule using only brightness gets 4 of 9 and 0 of 17.

## Where the model looks

Grad-CAM heatmaps show which areas pushed the model towards each answer (red = strong).
These were made after the final test and changed nothing about the model.

![Grad-CAM heatmaps for eight test images](docs/gradcam_test.jpg)

These eight were picked before seeing their heatmaps. All 194 test images were also checked by eye:

| Heat is | Open-licence moons | Unpublished Moon photos | Potatoes |
|---|---|---|---|
| on the object | 20 | 111 | 46 |
| partly on it | 9 | 3 | 4 |
| on the background | 1 | 0 | 0 |

- **The one mistake (top left):** the "potato" heat is on the rocks. Shown only the rocks, the model
  says potato (99.7%). With most of the rocks cropped away it leans towards Moon, but at 73% it
  would answer "not sure", and an even tighter crop around the Moon still leans towards potato. So
  the rocks are the main cause, but a faint Moon in a blue sky is also hard for this model.
- **Right for partly the wrong reason:** in two photos with birds near a daytime Moon, much of the
  heat is on the birds.

**Why the background changes in training matter:** the same potatoes on black, shown to the model
trained without those changes and to the final one.

![The old model says Moon because of the black background, the final model says potato](docs/gradcam_before_after.jpg)

This is an edited validation image, not a test image, chosen because it shows the difference clearly.

Heatmaps are coarse (7×7 cells stretched over the image), and they show what influenced an
answer, not proof of why. Sorting them into the table above was a judgement by eye.
Photo credits are in [SOURCES.md](SOURCES.md).

## Validation results

These images helped choose the model, so the test results above are the ones to trust.

| Recall on 50 moons / 50 potatoes | Normal | Backgrounds swapped |
|---|---|---|
| Brightness rule (dark border = Moon) | 0.80 / 1.00 | 0.00 / 0.00 |
| Model without background changes in training | 1.00 / 1.00 | 1.00 / **0.50** |
| **Final model** | 1.00 / 1.00 | 1.00 / 1.00 |

The final model makes no mistakes here, so precision is also 1.00 for both classes. It
answers "not sure" once in 100 images.

"Swapped" puts potatoes on dark backgrounds and moons on bright skies. Without that kind of
change in training, the model gets half the potatoes wrong when they are on dark. Grad-CAM
heatmaps agree: that model often points at empty black sky as its reason for "Moon", while
the final model mostly points at the object.

## Dataset

| Split | Moon | Potato |
|---|---|---|
| train | 200 (166 dark background) | 164 (12 dark) |
| val | 50 (42 dark) | 50 (4 dark) |
| test | 30 open-licence (15 dark) + 114 unpublished | 50 (9 dark) |

- "Potato" means raw, whole potatoes. Cooked, cut and sweet potatoes were rejected.
- All images were checked by eye on contact sheets.
- Photos by the same author always stay in the same split.
- In `data/test/moon/`, unpublished photos start with `mine_` and the others with `open_`, so
  results can be reported separately.

Sources and licences are in [SOURCES.md](SOURCES.md).

## Limitations

- **Background shortcut:** most Moon photos are dark and most potato photos are not. The
  dataset includes daytime moons and potatoes on dark backgrounds, and training swaps
  backgrounds artificially. The test results suggest this works, but only 9 test potatoes
  are on dark backgrounds and 17 test moons on bright ones.
- **No "neither" answer:** the model only knows two classes and leans towards Moon. It calls
  a plain blue or grey image "Moon" with 99% confidence.
- **Confident mistakes:** "not sure" was never used on the test set, and the one wrong answer
  had 99% confidence. High confidence does not mean the answer is right.
- **Class mix:** the test has 144 moons and 50 potatoes, which makes Moon precision look better
  and potato precision look worse than an even mix would.
- **Object size:** potatoes from Open Images are cropped tightly, while moons are often
  small in the frame. The model could learn size instead of the object.
- **Unpublished photos:** they come from one camera, about 15 are close to repeats of another, and 112
  of 114 have dark backgrounds. The 95% range for that group is therefore a bit too narrow,
  and it says little about daytime moons.
- **Test images were seen by eye** while sorting the dataset, but the model was only run on
  them once.
- The training set is small, and has fewer potatoes than the 200 planned.

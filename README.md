# Moon or Potato?

A funny image classifier: upload a photo, and it decides whether it's the Moon or a
potato, with a confidence score and a dramatic verdict. Built with Python and PyTorch.

**Status:** the dataset and a trained model are done. The final test and the web demo are not.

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
python scripts/gradcam.py                     # heatmaps in results/
```

The model is a ResNet18 pretrained on ImageNet and fine-tuned on the training images.
It uses the Mac GPU (`mps`) when available. Below 80% confidence it answers "not sure".

## Validation results

These are **not** final results: the test set has not been used yet.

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
  backgrounds artificially. The swap test uses the same kind of edits, so it is optimistic:
  validation has only 4 real potatoes on dark and 8 real moons on bright backgrounds.
- **No "neither" answer:** the model only knows two classes and leans towards Moon. It calls
  a plain blue or grey image "Moon" with 99% confidence.
- **Small validation set:** one mistake is 2 points, and the saved model was chosen using
  these same images, so expect the test result to be lower.
- **Object size:** potatoes from Open Images are cropped tightly, while moons are often
  small in the frame. The model could learn size instead of the object.
- **Unpublished photos:** they come from one camera, and some are near-identical shots from the same
  night, so they count for less than 114 independent photos.
- The training set is small, and has fewer potatoes than the 200 planned.

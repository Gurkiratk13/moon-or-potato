# Moon or Potato?

A funny image classifier: upload a photo, and it decides whether it's the Moon or a
potato, with a confidence score and a dramatic verdict. Built with Python and PyTorch.

**Status:** milestone 1 of the project, the dataset, is done. There is no model yet.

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
  dataset includes daytime moons and potatoes on dark backgrounds, but a model could still
  learn "dark means Moon". This needs checking once there is a model.
- **Object size:** potatoes from Open Images are cropped tightly, while moons are often
  small in the frame. The model could learn size instead of the object.
- **Unpublished photos:** they come from one camera, and some are near-identical shots from the same
  night, so they count for less than 114 independent photos.
- The training set is small, and has fewer potatoes than the 200 planned.

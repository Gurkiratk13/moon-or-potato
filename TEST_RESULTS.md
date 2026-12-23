# Results on the test set

Model SHA-256 `de5b8261a49d`, "not sure" below 80% confidence, 194 images.

## Confusion matrix (with "not sure")

| Truth | said Moon | said potato | not sure | total |
| --- | --- | --- | --- | --- |
| open-licence moons | 29 | 1 | 0 | 30 |
| unpublished Moon photos | 114 | 0 | 0 | 114 |
| potatoes | 0 | 50 | 0 | 50 |

## Confusion matrix (every image answered)

| Truth | said Moon | said potato | total |
| --- | --- | --- | --- |
| open-licence moons | 29 | 1 | 30 |
| unpublished Moon photos | 114 | 0 | 114 |
| potatoes | 0 | 50 | 50 |

## Results per group

| Group | Recall, every image answered | 95% range | Correct, with "not sure" | Wrong | Not sure | Accuracy when it answers |
| --- | --- | --- | --- | --- | --- | --- |
| open-licence moons | 96.7% (29/30) | 83% to 99% | 96.7% (29/30) | 3.3% (1/30) | 0.0% (0/30) | 96.7% (29/30) |
| unpublished Moon photos | 100.0% (114/114) | 97% to 100% | 100.0% (114/114) | 0.0% (0/114) | 0.0% (0/114) | 100.0% (114/114) |
| potatoes | 100.0% (50/50) | 93% to 100% | 100.0% (50/50) | 0.0% (0/50) | 0.0% (0/50) | 100.0% (50/50) |

## Precision and recall per class

**all images, every image answered**

| Class | Precision | Recall |
| --- | --- | --- |
| moon | 100.0% (143/143) | 99.3% (143/144) |
| potato | 98.0% (50/51) | 100.0% (50/50) |

**all images, with "not sure"**

| Class | Precision | Recall |
| --- | --- | --- |
| moon | 100.0% (143/143) | 99.3% (143/144) |
| potato | 98.0% (50/51) | 100.0% (50/50) |

**open-licence moons and potatoes only, every image answered**

| Class | Precision | Recall |
| --- | --- | --- |
| moon | 100.0% (29/29) | 96.7% (29/30) |
| potato | 98.0% (50/51) | 100.0% (50/50) |

**open-licence moons and potatoes only, with "not sure"**

| Class | Precision | Recall |
| --- | --- | --- |
| moon | 100.0% (29/29) | 96.7% (29/30) |
| potato | 98.0% (50/51) | 100.0% (50/50) |

With "not sure", unsure images count as missed in recall and are left out of precision.

## By background

| Group | Background | Recall, every image answered | Not sure | Brightness-only rule |
| --- | --- | --- | --- | --- |
| open-licence moons | dark | 100.0% (15/15) | 0 | 93.3% (14/15) |
| open-licence moons | bright | 93.3% (14/15) | 0 | 0.0% (0/15) |
| unpublished Moon photos | dark | 100.0% (112/112) | 0 | 99.1% (111/112) |
| unpublished Moon photos | bright | 100.0% (2/2) | 0 | 0.0% (0/2) |
| potatoes | dark | 100.0% (9/9) | 0 | 44.4% (4/9) |
| potatoes | bright | 100.0% (41/41) | 0 | 100.0% (41/41) |

## Wrong and "not sure" images

| Image | Group | Best guess | Confidence | Result |
| --- | --- | --- | --- | --- |
| open_commons_51974764.jpg | open-licence moons | potato | 0.99 | wrong |

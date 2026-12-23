# Image sources

Every downloaded image is listed in [`sources.csv`](sources.csv) with its title, author,
licence, original page and any changes made. That file is the attribution record the
CC BY and CC BY-SA licences require. It also lists images rejected during review
(see [`rejected.txt`](rejected.txt)), which are not used in the dataset.

| Set | Class | Images used | Splits | Licence |
|---|---|---|---|---|
| [NASA Image Library](https://images.nasa.gov) | Moon | 42 | train, val, test | Public domain. Items mentioning a copyright or courtesy credit were skipped. |
| [Wikimedia Commons](https://commons.wikimedia.org) | Moon | 238 | train, val, test | CC0, public domain, CC BY or CC BY-SA |
| [Wikimedia Commons](https://commons.wikimedia.org) | Potato | 119 | train, val, test | CC0, public domain, CC BY or CC BY-SA |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) | Potato | 145 | train, val, test | CC BY 2.0 (as listed by Open Images) |
| Unpublished photos | Moon | 114 | test only | Taken for this project, not included in this repository |

## Changes made
- All images were resized to at most 1000 px and saved as JPEG without metadata.
- Open Images photos were cropped to the largest labelled potato box. The box is recorded in `sources.csv`.

The images themselves are not stored in this repository.

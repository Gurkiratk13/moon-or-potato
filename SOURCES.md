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

The dataset images are not stored in this repository. The only photos in it are the small ones
in the README figures and the four demo examples, all listed below.

## Photos in the README figures
`docs/gradcam_test.jpg` and `docs/gradcam_before_after.jpg` show these photos, resized to small
squares, with a Grad-CAM heatmap added. The potatoes in the second figure were also cropped to an
oval and placed on a black background.

| Where | Photo | Author | Licence |
|---|---|---|---|
| test figure, faint daytime Moon | [Moon rise over the Mojave - panoramio.jpg](https://commons.wikimedia.org/wiki/File:Moon_rise_over_the_Mojave_-_panoramio.jpg) | Zzyzx | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| test figure, Moon on dark | [Puesta de luna llena en un cerro de Jesús María, Aguascalientes 05.jpg](https://commons.wikimedia.org/wiki/File:Puesta_de_luna_llena_en_un_cerro_de_Jes%C3%BAs_Mar%C3%ADa,_Aguascalientes_05.jpg) | Luisalvaz | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| test figure, Moon on bright | [Full moon (52673285864).jpg](https://commons.wikimedia.org/wiki/File:Full_moon_(52673285864).jpg) | USFWS Pacific Southwest Region | Public domain |
| test figure, potato on dark | [Baking Taters](https://www.flickr.com/photos/brianlauer/16406496976) | Brian Lauer | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| test figure, potatoes on dark | [p in a b](https://www.flickr.com/photos/realsmiley/3966434835) | Matthias Rhomberg | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| test figure, potato on bright | [Potato with green spot and growing potato sprout.jpg](https://commons.wikimedia.org/wiki/File:Potato_with_green_spot_and_growing_potato_sprout.jpg) | Rollcloud | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| old vs final model figure | [Nhoque ao pomodoro com manjericão](https://www.flickr.com/photos/leorey/13978286879) | Leo Rey | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| test figure, "unpublished photo" (2) | Unpublished photos | Taken for this project | All rights reserved |

`docs/blurry_moon.jpg` shows two unpublished photos, cropped and resized. One of them is also in the
test figure.

## Demo examples
The four photos in `examples/` are also in the test figure above, where their authors and licences
are listed. They were resized. They are test images, so the demo shows results already reported.

| File | Photo in the table above |
|---|---|
| `moon_over_hill.jpg` | Moon on dark (Luisalvaz) |
| `dark_potatoes.jpg` | potatoes on dark (Matthias Rhomberg) |
| `knobbly_potato.jpg` | potato on bright (Rollcloud) |
| `the_one_that_fooled_it.jpg` | faint daytime Moon (Zzyzx) |

# Image credits

## Photos (`photos/`)

The four photos come from Wikimedia Commons. They were downloaded on 2026-12-09, center-cropped to 3:2,
resized to 720x480 and saved as JPEG without metadata. The licenses are those stated on the file pages.

| File | Original | Author | License |
|---|---|---|---|
| `photos/meadow.jpg` | [Wildflowers bloom thickly in the meadow at Tipsoo Lake](https://commons.wikimedia.org/wiki/File:Wildflowers_bloom_thickly_in_the_meadow_at_Tipsoo_Lake_(1d7ea822-f1ab-3598-b23a-25dec5a42436).JPG) | NPS Photo (U.S. National Park Service) | Public domain (work of the U.S. National Park Service) |
| `photos/low_contrast.jpg` | [Views of the Thunderer on a cloudy, winter day](https://commons.wikimedia.org/wiki/File:Views_of_the_Thunderer_on_a_cloudy,_winter_day_(52564032209).jpg) | NPS / Addy Falgoust (Flickr: YellowstoneNPS) | Public domain (work of the U.S. National Park Service) |
| `photos/haze.jpg` | [Foggy morning near Tower Junction](https://commons.wikimedia.org/wiki/File:Foggy_morning_near_Tower_Junction_(50513732883).jpg) | NPS / Jacob W. Frank (Flickr: YellowstoneNPS) | Public domain (work of the U.S. National Park Service) |
| `photos/object.jpg` | [Solifuge on white background, 2026-09-28](https://commons.wikimedia.org/wiki/File:Solifuge_on_white_background,_2026-09-28.jpg) | NathanScientific | CC0 1.0 Universal |

## Inputs made from the photos (`inputs/`)

`examples/make_gallery.py` makes these files; they are marked in the gallery.

| File | Made from | How | Gallery label |
|---|---|---|---|
| `inputs/color_cast.jpg` | `meadow.jpg` | blue x0.55, green x0.80 | synthetic input |
| `inputs/frame1.jpg`, `inputs/frame2.jpg` | `meadow.jpg` | two 704x464 crops; the content of frame 2 is moved 3 px right and 2 px down | synthetic pair |
| `inputs/document.png` | (none) | text drawn by the script, multiplied by a left-to-right light gradient and a diagonal shadow, Gaussian noise (seed 0) | synthetic input |
| `inputs/hog_crop.png`, `inputs/template.png` | `meadow.jpg` | gray crops, 64x128 and 64x64 | |
| `inputs/noisy_sp.png` | `meadow.jpg` | `dip-algo noise_removal.add_salt_and_pepper_noise_to_image` | |
| `inputs/half.png`, `inputs/half_noisy.png` | `meadow.jpg` | `dip-algo image_processing.make_half_size_image_using_mean`, the second after `noise_removal.add_gaussian_noise_to_image` | |
| `inputs/object_binary.png` | `object.jpg` | `dip-algo image_enhancement.make_negative_image`, then `image_binarization.run_otsu` | |

The images in `gallery/` are results of the `dip-algo` commands that `examples/make_gallery.py` runs.

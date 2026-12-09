# Gallery

Inputs and results of one to three functions per module, made by `examples/make_gallery.py` with the `dip-algo` command line. Photos are listed in [images/ATTRIBUTION.md](images/ATTRIBUTION.md). A *synthetic input* was made by a script; a *synthetic pair* is two crops of one photo shifted against each other.

## [blob_center_prediction](algorithms/blob_center_prediction.md)

| Input: frame 1 (synthetic pair) | Input: frame 2 (synthetic pair) | binary | cur show image | predict show image |
|---|---|---|---|---|
| ![Input: frame 1 (synthetic pair)](images/inputs/frame1.jpg) | ![Input: frame 2 (synthetic pair)](images/inputs/frame2.jpg) | ![binary](images/gallery/blob_002_binary.png) | ![cur show image](images/gallery/blob_002_cur_show_image.jpg) | ![predict show image](images/gallery/blob_002_predict_show_image.jpg) |

`--threshold=245` (the default 150 finds more blobs than the original limit of 300); results of the second frame

## [clahe](algorithms/clahe.md)

| Input | CLAHE |
|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![CLAHE](images/gallery/clahe.jpg) |

## [color_constancy](algorithms/color_constancy.md)

| Input:  (synthetic input) | Gray World | Max RGB |
|---|---|---|
| ![Input:  (synthetic input)](images/inputs/color_cast.jpg) | ![Gray World](images/gallery/gray_world.jpg) | ![Max RGB](images/gallery/max_rgb.jpg) |

## [color_conversion](algorithms/color_conversion.md)

| Input | HSL plane h | HSL plane l | HSL plane s |
|---|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![HSL plane h](images/gallery/hsl_h.jpg) | ![HSL plane l](images/gallery/hsl_l.jpg) | ![HSL plane s](images/gallery/hsl_s.jpg) |

## [color_split_and_merge](algorithms/color_split_and_merge.md)

| Input | Lab plane 1 | Lab plane 2 | Lab plane 3 |
|---|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![Lab plane 1](images/gallery/lab_1.png) | ![Lab plane 2](images/gallery/lab_2.png) | ![Lab plane 3](images/gallery/lab_3.jpg) |

As in the original, L saturates for most colors because XYZ is not normalized.

## [combined_local_global_of](algorithms/combined_local_global_of.md)

| Input: frame 1 (synthetic pair) | Input: frame 2 (synthetic pair) | flow (color coded) |
|---|---|---|
| ![Input: frame 1 (synthetic pair)](images/inputs/frame1.jpg) | ![Input: frame 2 (synthetic pair)](images/inputs/frame2.jpg) | ![flow (color coded)](images/gallery/clg_color.png) |

Frame 2 is frame 1 moved 3 px right and 2 px down; mean flow u = 2.97, v = 1.98 px. A uniform shift gives one color.

## [corner_detection](algorithms/corner_detection.md)

| Input | FAST-9 (4283 corners) | OAST 9-16 (2228 corners) |
|---|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![FAST-9 (4283 corners)](images/gallery/fast9.jpg) | ![OAST 9-16 (2228 corners)](images/gallery/oast9_16.jpg) |

## [de_noising](algorithms/de_noising.md)

| Input: half-size input with Gaussian noise | DCT denoising |
|---|---|
| ![Input: half-size input with Gaussian noise](images/inputs/half_noisy.png) | ![DCT denoising](images/gallery/dct_denoising.png) |

## [dehazing](algorithms/dehazing.md)

| Input | dark channel prior |
|---|---|
| ![Input](images/photos/haze.jpg) | ![dark channel prior](images/gallery/dehazing.jpg) |

## [distance_transform](algorithms/distance_transform.md)

| Input: binary input (negative + Otsu of the object photo) | distance transform |
|---|---|
| ![Input: binary input (negative + Otsu of the object photo)](images/inputs/object_binary.png) | ![distance transform](images/gallery/distance_transform.png) |

## [edge_detection](algorithms/edge_detection.md)

| Input | Prewitt | Nevatia-Babu |
|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![Prewitt](images/gallery/prewitt.jpg) | ![Nevatia-Babu](images/gallery/nevatia.jpg) |

## [edge_preserving_smoothing](algorithms/edge_preserving_smoothing.md)

| Input | Kuwahara | bilateral |
|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![Kuwahara](images/gallery/kuwahara.jpg) | ![bilateral](images/gallery/bilateral.jpg) |

Pixels too close to the border are 0, as in the original.

## [exact_gaussian](algorithms/exact_gaussian.md)

| Input: half-size input | sampled kernel, direct |
|---|---|
| ![Input: half-size input](images/inputs/half.png) | ![sampled kernel, direct](images/gallery/exact_direct.png) |

As in the original, results are stored as `round(value) + 128`, so values of 127 and above are white.

## [gaussian_convolution](algorithms/gaussian_convolution.md)

| Input: half-size input | Deriche recursive filter |
|---|---|
| ![Input: half-size input](images/inputs/half.png) | ![Deriche recursive filter](images/gallery/deriche.png) |

As in the original, results are stored as `round(value) + 128`, so values of 127 and above are white.

## [histogram_distance](algorithms/histogram_distance.md)

| Input: half-size input | Input: with Gaussian noise |
|---|---|
| ![Input: half-size input](images/inputs/half.png) | ![Input: with Gaussian noise](images/inputs/half_noisy.png) |

values by method: 1: 0.3059, 2: 0.3299, 3: 0.4204, 4: 0.9608, 5: 0.9846, 6: 0.6331, 7: 0.996

## [hog_feature](algorithms/hog_feature.md)

| Input: 64x128 crop of the meadow photo |
|---|
| ![Input: 64x128 crop of the meadow photo](images/inputs/hog_crop.png) |

feature vector of 3780 values

## [image_binarization](algorithms/image_binarization.md)

| Input:  (synthetic input) | Otsu (global) | Sauvola (local) |
|---|---|---|
| ![Input:  (synthetic input)](images/inputs/document.png) | ![Otsu (global)](images/gallery/otsu.png) | ![Sauvola (local)](images/gallery/sauvola.png) |

## [image_blurring](algorithms/image_blurring.md)

| Input | 7x7 mean |
|---|---|
| ![Input](images/photos/meadow.jpg) | ![7x7 mean](images/gallery/blur_mean7.jpg) |

The one-pixel border is 0, as in the original.

## [image_effect](algorithms/image_effect.md)

| Input | emboss | 9x9 mosaic | dithering |
|---|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![emboss](images/gallery/emboss.jpg) | ![9x9 mosaic](images/gallery/mosaic.png) | ![dithering](images/gallery/dithering.png) |

As in the original, dithering writes only the top-left pixel of each block, so the result is dark.

## [image_enhancement](algorithms/image_enhancement.md)

| Input | histogram equalization | end-in search stretching |
|---|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![histogram equalization](images/gallery/histogram_equalization.jpg) | ![end-in search stretching](images/gallery/end_in_search.jpg) |

## [image_enhancement_ipol](algorithms/image_enhancement_ipol.md)

| Input | simplest color balance | retinex PDE |
|---|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![simplest color balance](images/gallery/color_balance.jpg) | ![retinex PDE](images/gallery/retinex_pde.jpg) |

## [image_labeling](algorithms/image_labeling.md)

| Input: binary input (negative + Otsu of the object photo) | union-find labels (16 components, random colors) |
|---|---|
| ![Input: binary input (negative + Otsu of the object photo)](images/inputs/object_binary.png) | ![union-find labels (16 components, random colors)](images/gallery/labels.png) |

## [image_processing](algorithms/image_processing.md)

| Input | half size (2x2 mean) | nearest neighbor, 240x160 |
|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![half size (2x2 mean)](images/gallery/half_size.png) | ![nearest neighbor, 240x160](images/gallery/nearest_240x160.png) |

## [image_pyramid_generation](algorithms/image_pyramid_generation.md)

| Input | level1 | level2 | level3 |
|---|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![level1](images/gallery/pyr_level1.png) | ![level2](images/gallery/pyr_level2.png) | ![level3](images/gallery/pyr_level3.png) |

## [image_quality_assessment](algorithms/image_quality_assessment.md)

| Input: half-size input | Input: with Gaussian noise |
|---|---|
| ![Input: half-size input](images/inputs/half.png) | ![Input: with Gaussian noise](images/inputs/half_noisy.png) |

PSNR 34.19, MSE 24.78, RMSE 4.978, NCC 0.9942, ZNCC -0.9941, MAD 3.964, SAD 3.425e+05, SSD 2.141e+06

## [image_representation](algorithms/image_representation.md)

| Input |
|---|
| ![Input](images/photos/meadow.jpg) |

mean 99.14, standard deviation 48.66, minimum 1, maximum 255

## [image_segmentation](algorithms/image_segmentation.md)

| Input | k-means |
|---|---|
| ![Input](images/photos/meadow.jpg) | ![k-means](images/gallery/kmeans.jpg) |

## [image_sharpening](algorithms/image_sharpening.md)

| Input | unsharp filter (original - blur, +128) |
|---|---|
| ![Input](images/photos/meadow.jpg) | ![unsharp filter (original - blur, +128)](images/gallery/unsharp.jpg) |

## [kanade_lucas_tomasi_tracker](algorithms/kanade_lucas_tomasi_tracker.md)

| Input: frame 1 (synthetic pair) | Input: frame 2 (synthetic pair) | features, frame 1 | features, frame 2 |
|---|---|---|---|
| ![Input: frame 1 (synthetic pair)](images/inputs/frame1.jpg) | ![Input: frame 2 (synthetic pair)](images/inputs/frame2.jpg) | ![features, frame 1](images/gallery/klt_drawn1.jpg) | ![features, frame 2](images/gallery/klt_drawn2.jpg) |

## [local_binary_pattern](algorithms/local_binary_pattern.md)

| Input | original LBP |
|---|---|
| ![Input](images/photos/meadow.jpg) | ![original LBP](images/gallery/lbp.jpg) |

## [localized_contrast](algorithms/localized_contrast.md)

| Input | localized contrast |
|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![localized contrast](images/gallery/localized_contrast.png) |

## [maximally_stable_extremal_regions](algorithms/maximally_stable_extremal_regions.md)

| Input | MSER ellipses |
|---|---|
| ![Input](images/photos/object.jpg) | ![MSER ellipses](images/gallery/mser.png) |

## [morphology_processing](algorithms/morphology_processing.md)

| Input | Input: binary input | gray dilation | binary opening, 5x5 circle |
|---|---|---|---|
| ![Input](images/photos/meadow.jpg) | ![Input: binary input](images/inputs/object_binary.png) | ![gray dilation](images/gallery/gray_dilation.jpg) | ![binary opening, 5x5 circle](images/gallery/binary_opening.png) |

## [multi_scale_retinex](algorithms/multi_scale_retinex.md)

| Input | MSRCR |
|---|---|
| ![Input](images/photos/low_contrast.jpg) | ![MSRCR](images/gallery/msr.jpg) |

## [noise_removal](algorithms/noise_removal.md)

| Input: salt-and-pepper noise added | constant-time median |
|---|---|
| ![Input: salt-and-pepper noise added](images/inputs/noisy_sp.png) | ![constant-time median](images/gallery/ctmf.jpg) |

## [saliency_detection](algorithms/saliency_detection.md)

| Input | frequency-tuned | maximum symmetric surround |
|---|---|---|
| ![Input](images/photos/object.jpg) | ![frequency-tuned](images/gallery/saliency_ft.png) | ![maximum symmetric surround](images/gallery/saliency_mss.png) |

## [ssim](algorithms/ssim.md)

| Input: half-size input | Input: with Gaussian noise |
|---|---|
| ![Input: half-size input](images/inputs/half.png) | ![Input: with Gaussian noise](images/inputs/half_noisy.png) |

SSIM 0.9837, MS-SSIM 0.9930

## [template_matching](algorithms/template_matching.md)

| Input: image | Input: 64x64 template cut from the image | NCC match |
|---|---|---|
| ![Input: image](images/photos/meadow.jpg) | ![Input: 64x64 template cut from the image](images/inputs/template.png) | ![NCC match](images/gallery/template_ncc.jpg) |

## [variational_of](algorithms/variational_of.md)

| Input: frame 1 (synthetic pair) | Input: frame 2 (synthetic pair) | flow (color coded) |
|---|---|---|
| ![Input: frame 1 (synthetic pair)](images/inputs/frame1.jpg) | ![Input: frame 2 (synthetic pair)](images/inputs/frame2.jpg) | ![flow (color coded)](images/gallery/variational_color.jpg) |

Frame 2 is frame 1 moved 3 px right and 2 px down; mean flow u = 1.48, v = -0.99 px. As in the original, v is positive for upward motion and larger shifts give smaller values; see [Notes](algorithms/variational_of.md#notes).

## Not shown

* [stereo_adaptive_weight](algorithms/stereo_adaptive_weight.md): needs a stereo pair with depth; a shifted photo gives one disparity everywhere.
* [stereo_matching](algorithms/stereo_matching.md): needs a stereo pair with depth; a shifted photo gives one disparity everywhere.

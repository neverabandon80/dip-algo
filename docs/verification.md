# Verification

How the port was compared with the original C++ program, and the results. Measured on 2026-12-08 and 2026-12-09.

## Summary

| | Total | Equal |
|---|---:|---:|
| Cases | 308 | 304 |
| Input sets | 1432 | 1428 |
| Compared outputs | 2246 | 2243 |

A case is one menu entry of the original program, an input set one case with one input. The input set that raises `ValueError` is not counted in the outputs. No comparison uses a tolerance.

The test suite (`pytest`) gives 4116 passed and 8 xfailed, including 385 tests of the command line interface.

## Method

The original program was built with the same OpenCV version as the Python package (5.1.0). Its outputs are stored in `tests/golden`. The tests run the port on the same inputs, once with contiguous and once with non-contiguous arrays. Integer and floating-point outputs must be exactly equal.

The inputs are synthetic images: 64x48, 63x47, 33x17 and 8x6 pixels, pairs of 96x72 and 65x49 pixels, and 720x480 pixels for some cases. A case does not necessarily use all of them.

Settings other than the defaults were mostly compared with direct transcriptions of the original loops in the tests, not with the original program.

## Differences

| Case | Input | Result | Reason |
|---|---|---|---|
| IMAGE_ENHANCEMENT:28 | 64x48 | 1 value differs by 128 | The largest value of a channel becomes 127 or 255, depending on the last bit of the Fourier transform (FFTW in the original, numpy.fft in the port) |
| IMAGE_BINARIZATION:16 | 8x6 | 6 values differ by 255 | The original reads 256 bytes as a histogram from a 48-byte image. The port fills the missing bytes with 0, as the 720x480 buffer of the original program does |
| IMAGE_BINARIZATION:17 | 8x6 | 1 value differs by 255 | Same as above |
| EDGE_DETECTION:26 | 8x6 | `ValueError` | The border handling of the original reads outside the image. The port rejects images with a side below 8 pixels |

## Outputs compared in another way

In these cases, the output of the original depends on memory that it did not set, so it changes between runs.

| Case | Reason | Compared with |
|---|---|---|
| EDGE_DETECTION:6, 17 | Reads bytes outside the image | The original on an image surrounded by zeros |
| IMAGE_EFFECT:11 | Reads the byte after the image for almost every pixel | The original with zeros after the image, and the next values of `rand()` |
| NOISE_REMOVAL:23 | Reads before its weight buffer | The original with these weights set to 0 |
| IMAGE_QUALITY_ASSESSMENT:6 | Does not set the border of the edge map | The original with zero-filled memory |
| STEREO_MATCHING:2 | Uses a variable that is not set | The original with the variable set to 0 |
| IMAGE_REPRESENTATION:24 | Reads outside its buffer on the 8x6 input | Nothing: 3 outputs of this input are left out |
| EDGE_DETECTION:20, 21, 37, 38 | Does not set the 1-pixel border | Inner pixels only |

Algorithms with fixed 720x480 buffers could not be compared at other sizes.

## Speed

| | |
|---|---|
| CPU | AMD Ryzen 9 3900X, 12 cores, frequency governor schedutil |
| OS | Ubuntu 22.04.5, Linux 6.8.0 |
| Python | 3.13.5, NumPy 2.5.5, opencv-python 5.1.0.95, Numba 0.68.1 |
| C++ | GCC 11.4 `-O2 -ffp-contract=off`, assertions enabled, 64-bit, OpenCV 5.1.0 |
| Method | 720x480 synthetic image (64x128 for HOG_EXTRACTION:1), one thread, median of 40 runs after 2 warm-up runs, one program at a time |

Ratio = Python time / C++ time. Of the 306 cases measured on the common input, 305 have a ratio of 1.5 or less and 248 of 1 or less. The median is 0.66, the minimum 0.0001 and the maximum 1.55. The Python times were measured again for 0.2 under the same conditions as for 0.1; the C++ times are those measured for 0.1.

The first call was measured in a new process with an empty Numba cache, so it includes compilation.

Notes on single ratios:

* DE_NOISING:1: the port processes one patch at a time, while the original stores all patches. The results are equal.
* IMAGE_ENHANCEMENT:25: the original runs a search whose result it never uses. The port omits it.
* IMAGE_QUALITY_ASSESSMENT: the C++ times include copying an image and drawing text. KLT_TRACKER:1 includes the conversion of work images to 0..255.
* The Python times of some cases include extra outputs that only the tests need.
* TEMPLATE_MATCHING: on the common input both images have the same size, so no search takes place. See the next table.

Cases above 1.5, with the range of six measurements of the Python time (C++ time of 0.1):

| Case | Ratio | Range | Python ms |
|---|---:|---|---|
| CORNER_DETECTION:2 | 1.55 | 1.55-1.64 | 0.84-0.89 |

Cases measured on separate inputs (measured for 0.1, not measured again). For the last two, the original program fails on the common input:

| Case | Input | C++ ms | Python ms | Ratio |
|---|---|---:|---:|---:|
| TEMPLATE_MATCHING:1 (NCC) | 720x480 image, 32x32 template | 542.0 | 517.4 | 0.95 |
| TEMPLATE_MATCHING:2 (NGC) | Same | 295.1 | 277.9 | 0.94 |
| KALMAN_FILTER:1 | 720x480 image with 24 rectangles | 1.87 | 0.59 | 0.31 |
| IMAGE_LABELING:2 | Same | 1.53 | 1.84 | 1.20 |

To repeat the Python measurement of one module:

```bash
python benchmarks/bench.py tests.test_image_blurring --n 40
```

The C++ times are stored in `benchmarks/results`.

### By module

Ratios of the cases measured on the common input.

| Module | Implementation | Cases | Median ratio | Minimum-maximum | Longest first call, ms |
|---|---|---:|---:|---|---:|
| [blob_center_prediction](algorithms/blob_center_prediction.md) | Numba, cv2 | 1 | - | - | - |
| [clahe](algorithms/clahe.md) | Numba | 1 | 1.31 | 1.31-1.31 | 977 |
| [color_constancy](algorithms/color_constancy.md) | Numba | 3 | 0.88 | 0.48-0.89 | 417 |
| [color_conversion](algorithms/color_conversion.md) | NumPy, Numba | 13 | 0.86 | 0.54-1.44 | 416 |
| [color_split_and_merge](algorithms/color_split_and_merge.md) | NumPy, Numba | 20 | 0.72 | 0.41-1.02 | 395 |
| [combined_local_global_of](algorithms/combined_local_global_of.md) | Numba | 1 | 0.76 | 0.76-0.76 | 3546 |
| [corner_detection](algorithms/corner_detection.md) | Numba | 2 | 1.39 | 1.22-1.55 | 1485 |
| [de_noising](algorithms/de_noising.md) | Numba | 1 | 0.20 | 0.20-0.20 | 1540 |
| [dehazing](algorithms/dehazing.md) | Numba | 1 | 0.02 | 0.02-0.02 | 881 |
| [distance_transform](algorithms/distance_transform.md) | Numba | 1 | 0.87 | 0.87-0.87 | 777 |
| [edge_detection](algorithms/edge_detection.md) | Numba | 31 | 0.41 | 0.06-1.31 | 5121 |
| [edge_preserving_smoothing](algorithms/edge_preserving_smoothing.md) | Numba | 4 | 0.82 | 0.24-1.42 | 647 |
| [exact_gaussian](algorithms/exact_gaussian.md) | Numba, numpy.fft | 1 | 0.22 | 0.22-0.22 | 3116 |
| [gaussian_convolution](algorithms/gaussian_convolution.md) | Numba, numpy.fft | 1 | 0.84 | 0.84-0.84 | 2464 |
| [histogram_distance](algorithms/histogram_distance.md) | Numba | 1 | 0.82 | 0.82-0.82 | 1198 |
| [hog_feature](algorithms/hog_feature.md) | NumPy | 1 | 0.06 | 0.06-0.06 | 14 |
| [image_binarization](algorithms/image_binarization.md) | Numba | 24 | 0.70 | 0.19-1.28 | 1077 |
| [image_blurring](algorithms/image_blurring.md) | Numba | 4 | 0.78 | 0.16-0.89 | 290 |
| [image_effect](algorithms/image_effect.md) | Numba | 10 | 0.39 | 0.20-1.05 | 506 |
| [image_enhancement](algorithms/image_enhancement.md) | Numba | 18 | 0.57 | 0.03-1.48 | 910 |
| [image_enhancement_ipol](algorithms/image_enhancement_ipol.md) | Numba, numpy.fft | 11 | 0.39 | 0.00-1.41 | 3414 |
| [image_labeling](algorithms/image_labeling.md) | Numba, cv2 | 5 | 1.02 | 0.90-1.13 | 3201 |
| [image_processing](algorithms/image_processing.md) | NumPy, Numba | 4 | 0.35 | 0.11-1.28 | 1308 |
| [image_pyramid_generation](algorithms/image_pyramid_generation.md) | Numba | 1 | 0.23 | 0.23-0.23 | 188 |
| [image_quality_assessment](algorithms/image_quality_assessment.md) | Numba | 7 | 0.65 | 0.56-0.76 | 918 |
| [image_representation](algorithms/image_representation.md) | NumPy, Numba | 4 | 0.18 | 0.11-0.78 | 237 |
| [image_segmentation](algorithms/image_segmentation.md) | Numba | 1 | 0.73 | 0.73-0.73 | 3191 |
| [image_sharpening](algorithms/image_sharpening.md) | NumPy, Numba | 3 | 0.70 | 0.61-0.76 | 257 |
| [kanade_lucas_tomasi_tracker](algorithms/kanade_lucas_tomasi_tracker.md) | Numba, cv2 | 1 | 0.33 | 0.33-0.33 | 1941 |
| [local_binary_pattern](algorithms/local_binary_pattern.md) | Numba | 1 | 0.19 | 0.19-0.19 | 687 |
| [localized_contrast](algorithms/localized_contrast.md) | Numba | 1 | 0.62 | 0.62-0.62 | 1243 |
| [maximally_stable_extremal_regions](algorithms/maximally_stable_extremal_regions.md) | Numba | 1 | 0.60 | 0.60-0.60 | 1930 |
| [morphology_processing](algorithms/morphology_processing.md) | NumPy, Numba | 58 | 0.65 | 0.03-0.98 | 987 |
| [multi_scale_retinex](algorithms/multi_scale_retinex.md) | Numba | 1 | 0.57 | 0.57-0.57 | 1340 |
| [noise_removal](algorithms/noise_removal.md) | Numba | 55 | 1.07 | 0.01-1.32 | 1900 |
| [saliency_detection](algorithms/saliency_detection.md) | Numba, cv2 | 3 | 0.44 | 0.42-0.55 | 1492 |
| [ssim](algorithms/ssim.md) | Numba | 2 | 0.31 | 0.30-0.32 | 1709 |
| [stereo_adaptive_weight](algorithms/stereo_adaptive_weight.md) | Numba | 1 | 0.13 | 0.13-0.13 | 3064 |
| [stereo_matching](algorithms/stereo_matching.md) | Numba | 6 | 0.13 | 0.10-0.24 | 1216 |
| [template_matching](algorithms/template_matching.md) | Numba, cv2 | 2 | 1.09 | 1.01-1.16 | 337 |
| [variational_of](algorithms/variational_of.md) | Numba, cv2 | 1 | 0.77 | 0.77-0.77 | 2896 |

### By case

"Equal inputs" is the number of input sets with equal results / all input sets.

(b) Measured on a separate input. (c) Compared with a modified run of the original. (d) Part of an output is not compared. (e) See [Differences](#differences).

| Module | Case | Equal inputs | C++ ms | Python ms | Ratio | First call ms |
|---|---|---|---:|---:|---:|---:|
| blob_center_prediction | KALMAN_FILTER:1 | 4/4 | 1.87 | 0.59 | 0.31 (b) | 5000 |
| clahe | IMAGE_ENHANCEMENT:1 | 4/4 | 1.508 | 1.971 | 1.31 | 977 |
| color_constancy | COLOR_CONSTANCY:1 | 4/4 | 8.026 | 7.169 | 0.89 | 405 |
| color_constancy | COLOR_CONSTANCY:2 | 4/4 | 8.130 | 7.129 | 0.88 | 417 |
| color_constancy | COLOR_CONSTANCY:3 | 4/4 | 1.986 | 0.962 | 0.48 | 399 |
| color_conversion | COLOR_CONVERSION:1 | 4/4 | 0.715 | 0.394 | 0.55 | 276 |
| color_conversion | COLOR_CONVERSION:2 | 4/4 | 0.992 | 1.250 | 1.26 | 1 |
| color_conversion | COLOR_CONVERSION:4 | 4/4 | 4.834 | 4.207 | 0.87 | 410 |
| color_conversion | COLOR_CONVERSION:5 | 4/4 | 4.928 | 4.315 | 0.88 | 416 |
| color_conversion | COLOR_CONVERSION:6 | 4/4 | 6.705 | 3.801 | 0.57 | 361 |
| color_conversion | COLOR_CONVERSION:7 | 4/4 | 0.577 | 0.311 | 0.54 | 0 |
| color_conversion | COLOR_CONVERSION:8 | 4/4 | 0.924 | 0.832 | 0.90 | 267 |
| color_conversion | COLOR_CONVERSION:9 | 4/4 | 2.497 | 1.730 | 0.69 | 386 |
| color_conversion | COLOR_CONVERSION:10 | 4/4 | 2.089 | 1.864 | 0.89 | 349 |
| color_conversion | COLOR_CONVERSION:11 | 4/4 | 2.072 | 2.994 | 1.44 | 4 |
| color_conversion | COLOR_CONVERSION:12 | 4/4 | 3.330 | 2.503 | 0.75 | 388 |
| color_conversion | COLOR_CONVERSION:13 | 4/4 | 3.533 | 2.856 | 0.81 | 360 |
| color_conversion | COLOR_CONVERSION:14 | 4/4 | 2.071 | 1.779 | 0.86 | 321 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:1 | 4/4 | 2.460 | 1.676 | 0.68 | 270 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:2 | 4/4 | 10.020 | 9.610 | 0.96 | 364 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:3 | 4/4 | 1.052 | 0.535 | 0.51 | 1 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:4 | 4/4 | 1.436 | 0.593 | 0.41 | 1 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:5 | 4/4 | 6.190 | 5.062 | 0.82 | 338 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:6 | 4/4 | 5.059 | 4.197 | 0.83 | 317 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:7 | 4/4 | 2.003 | 1.277 | 0.64 | 315 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:8 | 4/4 | 1.972 | 1.290 | 0.65 | 318 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:9 | 4/4 | 1.903 | 1.460 | 0.77 | 310 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:10 | 4/4 | 18.202 | 18.603 | 1.02 | 373 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:11 | 4/4 | 12.415 | 12.399 | 1.00 | 395 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:12 | 4/4 | 2.749 | 2.144 | 0.78 | 308 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:13 | 4/4 | 2.080 | 1.235 | 0.59 | 344 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:14 | 4/4 | 1.971 | 1.339 | 0.68 | 320 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:15 | 4/4 | 2.778 | 1.720 | 0.62 | 299 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:16 | 4/4 | 2.463 | 1.517 | 0.62 | 280 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:17 | 4/4 | 8.038 | 7.462 | 0.93 | 375 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:18 | 4/4 | 2.555 | 1.185 | 0.46 | 303 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:19 | 4/4 | 11.439 | 10.520 | 0.92 | 322 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:20 | 4/4 | 2.700 | 2.081 | 0.77 | 322 |
| combined_local_global_of | OPTICAL_FLOW:1 | 3/3 | 328.163 | 248.877 | 0.76 | 3546 |
| corner_detection | CORNER_DETECTION:2 | 3/3 | 0.542 | 0.838 | **1.55** | 1485 |
| corner_detection | CORNER_DETECTION:3 | 3/3 | 0.530 | 0.649 | 1.22 | 1363 |
| de_noising | DE_NOISING:1 | 4/4 | 2238.878 | 443.939 | 0.20 | 1540 |
| dehazing | DE_HAZING:1 | 1/1 | 446.412 | 9.920 | 0.02 | 881 |
| distance_transform | DISTANCE_TRANSFORM:1 | 5/5 | 5.351 | 4.676 | 0.87 | 777 |
| edge_detection | EDGE_DETECTION:4 | 5/5 | 27.494 | 19.212 | 0.70 | 792 |
| edge_detection | EDGE_DETECTION:6 | 5/5 (c) | 2.122 | 2.780 | 1.31 | 363 |
| edge_detection | EDGE_DETECTION:7 | 5/5 | 0.425 | 0.135 | 0.32 | 223 |
| edge_detection | EDGE_DETECTION:8 | 5/5 | 0.917 | 0.251 | 0.27 | 264 |
| edge_detection | EDGE_DETECTION:9 | 5/5 | 0.490 | 0.134 | 0.27 | 220 |
| edge_detection | EDGE_DETECTION:13 | 5/5 | 1.750 | 0.704 | 0.40 | 403 |
| edge_detection | EDGE_DETECTION:14 | 5/5 | 1.815 | 0.785 | 0.43 | 416 |
| edge_detection | EDGE_DETECTION:15 | 5/5 | 13.583 | 4.159 | 0.31 | 471 |
| edge_detection | EDGE_DETECTION:16 | 5/5 | 41.677 | 2.316 | 0.06 | 238 |
| edge_detection | EDGE_DETECTION:17 | 5/5 (c) | 3.544 | 3.125 | 0.88 | 261 |
| edge_detection | EDGE_DETECTION:18 | 5/5 | 1.208 | 0.248 | 0.21 | 729 |
| edge_detection | EDGE_DETECTION:19 | 5/5 | 1.421 | 0.588 | 0.41 | 277 |
| edge_detection | EDGE_DETECTION:20 | 5/5 (d) | 1.698 | 0.984 | 0.58 | 696 |
| edge_detection | EDGE_DETECTION:21 | 5/5 (d) | 3.069 | 1.560 | 0.51 | 735 |
| edge_detection | EDGE_DETECTION:22 | 5/5 | 1.189 | 0.324 | 0.27 | 305 |
| edge_detection | EDGE_DETECTION:23 | 5/5 | 0.533 | 0.034 | 0.06 | 275 |
| edge_detection | EDGE_DETECTION:26 | 4/5 (e) | 136.067 | 85.061 | 0.63 | 5121 |
| edge_detection | EDGE_DETECTION:27 | 5/5 | 4.109 | 4.817 | 1.17 | 1807 |
| edge_detection | EDGE_DETECTION:33 | 5/5 | 4.728 | 3.600 | 0.76 | 583 |
| edge_detection | EDGE_DETECTION:34 | 5/5 | 0.638 | 0.166 | 0.26 | 381 |
| edge_detection | EDGE_DETECTION:35 | 5/5 | 0.674 | 0.164 | 0.24 | 387 |
| edge_detection | EDGE_DETECTION:36 | 5/5 | 1.015 | 0.263 | 0.26 | 375 |
| edge_detection | EDGE_DETECTION:37 | 5/5 (d) | 1.651 | 0.918 | 0.56 | 727 |
| edge_detection | EDGE_DETECTION:38 | 5/5 (d) | 3.090 | 1.534 | 0.50 | 720 |
| edge_detection | EDGE_DETECTION:41 | 5/5 | 13.496 | 11.121 | 0.82 | 326 |
| edge_detection | EDGE_DETECTION:42 | 5/5 | 0.499 | 0.035 | 0.07 | 278 |
| edge_detection | EDGE_DETECTION:43 | 5/5 | 1.217 | 0.379 | 0.31 | 322 |
| edge_detection | EDGE_DETECTION:44 | 5/5 | 1.297 | 0.443 | 0.34 | 321 |
| edge_detection | EDGE_DETECTION:45 | 5/5 | 1.310 | 0.650 | 0.50 | 318 |
| edge_detection | EDGE_DETECTION:46 | 5/5 | 1.161 | 0.473 | 0.41 | 400 |
| edge_detection | EDGE_DETECTION:47 | 5/5 | 1.386 | 0.663 | 0.48 | 388 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:2 | 5/5 | 8.978 | 12.745 | 1.42 | 647 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:4 | 5/5 | 71.702 | 16.972 | 0.24 | 575 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:5 | 5/5 | 45.591 | 34.972 | 0.77 | 580 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:6 | 5/5 | 145.302 | 127.995 | 0.88 | 520 |
| exact_gaussian | IMAGE_REPRESENTATION:24 | 5/5 (d) | 617.785 | 135.518 | 0.22 | 3116 |
| gaussian_convolution | IMAGE_REPRESENTATION:23 | 5/5 | 10.194 | 8.553 | 0.84 | 2464 |
| histogram_distance | IMAGE_QUALITY_ASSESSMENT:10 | 5/5 | 1.169 | 0.956 | 0.82 | 1198 |
| hog_feature | HOG_EXTRACTION:1 | 2/2 | 13.010 | 0.739 | 0.06 | 14 |
| image_binarization | IMAGE_BINARIZATION:1 | 5/5 | 4.028 | 5.161 | 1.28 | 856 |
| image_binarization | IMAGE_BINARIZATION:2 | 5/5 | 12.695 | 5.890 | 0.46 | 623 |
| image_binarization | IMAGE_BINARIZATION:3 | 5/5 | 43.559 | 49.046 | 1.13 | 603 |
| image_binarization | IMAGE_BINARIZATION:4 | 5/5 | 8.836 | 9.256 | 1.05 | 882 |
| image_binarization | IMAGE_BINARIZATION:5 | 5/5 | 0.300 | 0.198 | 0.66 | 663 |
| image_binarization | IMAGE_BINARIZATION:6 | 5/5 | 0.513 | 0.326 | 0.64 | 608 |
| image_binarization | IMAGE_BINARIZATION:7 | 5/5 | 0.298 | 0.204 | 0.68 | 672 |
| image_binarization | IMAGE_BINARIZATION:8 | 5/5 | 0.297 | 0.217 | 0.73 | 610 |
| image_binarization | IMAGE_BINARIZATION:9 | 5/5 | 0.982 | 0.835 | 0.85 | 804 |
| image_binarization | IMAGE_BINARIZATION:11 | 5/5 | 0.284 | 0.226 | 0.80 | 757 |
| image_binarization | IMAGE_BINARIZATION:12 | 5/5 | 0.162 | 0.037 | 0.23 | 372 |
| image_binarization | IMAGE_BINARIZATION:13 | 5/5 | 0.405 | 0.315 | 0.78 | 380 |
| image_binarization | IMAGE_BINARIZATION:15 | 5/5 | 0.273 | 0.280 | 1.03 | 426 |
| image_binarization | IMAGE_BINARIZATION:16 | 4/5 (e) | 0.273 | 0.108 | 0.40 | 380 |
| image_binarization | IMAGE_BINARIZATION:17 | 4/5 (e) | 0.176 | 0.036 | 0.20 | 179 |
| image_binarization | IMAGE_BINARIZATION:18 | 5/5 | 0.285 | 0.203 | 0.71 | 431 |
| image_binarization | IMAGE_BINARIZATION:19 | 5/5 | 0.168 | 0.078 | 0.47 | 0 |
| image_binarization | IMAGE_BINARIZATION:20 | 5/5 | 0.493 | 0.408 | 0.83 | 410 |
| image_binarization | IMAGE_BINARIZATION:21 | 5/5 | 0.175 | 0.034 | 0.19 | 0 |
| image_binarization | IMAGE_BINARIZATION:22 | 5/5 | 92.122 | 38.449 | 0.42 | 552 |
| image_binarization | IMAGE_BINARIZATION:23 | 5/5 | 4.154 | 4.528 | 1.09 | 1077 |
| image_binarization | IMAGE_BINARIZATION:29 | 5/5 | 0.324 | 0.194 | 0.60 | 658 |
| image_binarization | IMAGE_BINARIZATION:31 | 5/5 | 0.313 | 0.305 | 0.97 | 570 |
| image_binarization | IMAGE_BINARIZATION:37 | 5/5 | 1.009 | 0.580 | 0.57 | 552 |
| image_blurring | IMAGE_BLURRING:1 | 5/5 | 2.334 | 1.824 | 0.78 | 268 |
| image_blurring | IMAGE_BLURRING:2 | 5/5 | 5.977 | 5.306 | 0.89 | 290 |
| image_blurring | IMAGE_BLURRING:3 | 5/5 | 2.319 | 1.786 | 0.77 | 276 |
| image_blurring | IMAGE_BLURRING:4 | 5/5 | 0.330 | 0.053 | 0.16 | 217 |
| image_effect | IMAGE_EFFECT:1 | 5/5 | 4.806 | 1.322 | 0.28 | 377 |
| image_effect | IMAGE_EFFECT:2 | 5/5 | 0.381 | 0.167 | 0.44 | 233 |
| image_effect | IMAGE_EFFECT:3 | 5/5 | 6.012 | 5.530 | 0.92 | 506 |
| image_effect | IMAGE_EFFECT:4 | 5/5 | 1.386 | 1.461 | 1.05 | 205 |
| image_effect | IMAGE_EFFECT:5 | 5/5 | 1.318 | 1.283 | 0.97 | 247 |
| image_effect | IMAGE_EFFECT:6 | 5/5 | 2.110 | 0.738 | 0.35 | 241 |
| image_effect | IMAGE_EFFECT:7 | 5/5 | 2.273 | 0.729 | 0.32 | 233 |
| image_effect | IMAGE_EFFECT:8 | 5/5 | 2.166 | 0.734 | 0.34 | 241 |
| image_effect | IMAGE_EFFECT:9 | 5/5 | 0.193 | 0.107 | 0.55 | 0 |
| image_effect | IMAGE_EFFECT:11 | 5/5 (c) | 7.308 | 1.494 | 0.20 | 280 |
| image_enhancement | IMAGE_ENHANCEMENT:3 | 5/5 | 0.288 | 0.296 | 1.03 | 763 |
| image_enhancement | IMAGE_ENHANCEMENT:4 | 5/5 | 0.449 | 0.307 | 0.68 | 689 |
| image_enhancement | IMAGE_ENHANCEMENT:5 | 5/5 | 0.222 | 0.310 | 1.40 | 550 |
| image_enhancement | IMAGE_ENHANCEMENT:7 | 5/5 | 0.490 | 0.313 | 0.64 | 663 |
| image_enhancement | IMAGE_ENHANCEMENT:8 | 5/5 | 0.269 | 0.308 | 1.14 | 730 |
| image_enhancement | IMAGE_ENHANCEMENT:9 | 5/5 | 0.563 | 0.149 | 0.26 | 381 |
| image_enhancement | IMAGE_ENHANCEMENT:10 | 5/5 | 0.693 | 0.183 | 0.26 | 542 |
| image_enhancement | IMAGE_ENHANCEMENT:11 | 5/5 | 0.286 | 0.325 | 1.14 | 854 |
| image_enhancement | IMAGE_ENHANCEMENT:12 | 5/5 | 0.307 | 0.455 | 1.48 | 684 |
| image_enhancement | IMAGE_ENHANCEMENT:13 | 5/5 | 1.416 | 0.186 | 0.13 | 576 |
| image_enhancement | IMAGE_ENHANCEMENT:14 | 5/5 | 2.288 | 0.183 | 0.08 | 457 |
| image_enhancement | IMAGE_ENHANCEMENT:15 | 5/5 | 5.669 | 0.188 | 0.03 | 515 |
| image_enhancement | IMAGE_ENHANCEMENT:16 | 5/5 | 0.431 | 0.316 | 0.73 | 791 |
| image_enhancement | IMAGE_ENHANCEMENT:17 | 5/5 | 0.366 | 0.294 | 0.80 | 721 |
| image_enhancement | IMAGE_ENHANCEMENT:18 | 3/3 | 3.654 | 1.631 | 0.45 | 771 |
| image_enhancement | IMAGE_ENHANCEMENT:19 | 4/4 | 7.788 | 1.803 | 0.23 | 910 |
| image_enhancement | IMAGE_ENHANCEMENT:20 | 5/5 | 0.113 | 0.010 | 0.08 | 0 |
| image_enhancement | IMAGE_ENHANCEMENT:31 | 5/5 | 0.507 | 0.255 | 0.50 | 594 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:22 | 5/5 | 27.163 | 0.396 | 0.01 | 398 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:23 | 5/5 | 0.222 | 0.312 | 1.41 | 838 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:24 | 4/4 | 2.328 | 0.750 | 0.32 | 2192 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:25 | 5/5 | 519.551 | 0.052 | 0.00 | 479 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:26 | 5/5 | 13.491 | 16.089 | 1.19 | 1358 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:27 | 5/5 | 69.507 | 10.457 | 0.15 | 1223 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:28 | 3/4 (e) | 202.522 | 34.956 | 0.17 | 1224 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:29 | 5/5 | 77.316 | 42.099 | 0.54 | 670 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:30 | 5/5 | 179.072 | 163.007 | 0.91 | 818 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:32 | 5/5 | 3800.393 | 2019.673 | 0.53 | 2965 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:34 | 5/5 | 139.925 | 55.186 | 0.39 | 3414 |
| image_labeling | IMAGE_LABELING:1 | 4/4 | 1.466 | 1.318 | 0.90 | 957 |
| image_labeling | IMAGE_LABELING:2 | 4/4 | 1.53 | 1.84 | 1.20 (b) | 760 |
| image_labeling | IMAGE_LABELING:3 | 5/5 | 1926.965 | 1879.503 | 0.98 | 3201 |
| image_labeling | IMAGE_LABELING:4 | 5/5 | 491.472 | 527.269 | 1.07 | 1588 |
| image_labeling | IMAGE_LABELING:5 | 4/4 | 3.977 | 4.498 | 1.13 | 2051 |
| image_processing | IMAGE_INTERPOLATION:1 | 5/5 | 7.913 | 3.760 | 0.48 | 4 |
| image_processing | IMAGE_INTERPOLATION:2 | 5/5 | 0.241 | 0.309 | 1.28 | 1308 |
| image_processing | ROI_EXTRACTION:1 | 5/5 | 0.038 | 0.004 | 0.11 | 0 |
| image_processing | ROI_EXTRACTION:2 | 5/5 | 0.267 | 0.062 | 0.23 | 0 |
| image_pyramid_generation | IMAGE_PYRAMID_GENERATION:1 | 1/1 | 0.120 | 0.028 | 0.23 | 188 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:1 | 5/5 | 0.824 | 0.534 | 0.65 | 670 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:2 | 5/5 | 0.754 | 0.441 | 0.58 | 658 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:3 | 5/5 | 0.785 | 0.442 | 0.56 | 659 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:4 | 5/5 | 0.995 | 0.754 | 0.76 | 790 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:5 | 5/5 | 0.814 | 0.529 | 0.65 | 731 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:6 | 5/5 (c) | 1.890 | 1.443 | 0.76 | 918 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:7 | 5/5 | 0.952 | 0.641 | 0.67 | 721 |
| image_representation | IMAGE_REPRESENTATION:10 | 5/5 | 0.581 | 0.456 | 0.78 | 237 |
| image_representation | IMAGE_REPRESENTATION:11 | 5/5 | 0.614 | 0.113 | 0.18 | 0 |
| image_representation | IMAGE_REPRESENTATION:12 | 5/5 | 0.239 | 0.027 | 0.11 | 0 |
| image_representation | IMAGE_REPRESENTATION:13 | 5/5 | 0.264 | 0.048 | 0.18 | 0 |
| image_segmentation | IMAGE_SEGMENTATION:5 | 4/4 | 43.644 | 31.845 | 0.73 | 3191 |
| image_sharpening | IMAGE_SHARPENING:1 | 5/5 | 2.449 | 1.713 | 0.70 | 243 |
| image_sharpening | IMAGE_SHARPENING:2 | 5/5 | 3.234 | 1.984 | 0.61 | 257 |
| image_sharpening | IMAGE_SHARPENING:3 | 5/5 | 2.710 | 2.068 | 0.76 | 245 |
| kanade_lucas_tomasi_tracker | KLT_TRACKER:1 | 3/3 | 68.938 | 22.710 | 0.33 | 1941 |
| local_binary_pattern | IMAGE_REPRESENTATION:2 | 5/5 | 137.738 | 26.831 | 0.19 | 687 |
| localized_contrast | IMAGE_ENHANCEMENT:2 | 5/5 | 17.016 | 10.596 | 0.62 | 1243 |
| maximally_stable_extremal_regions | MSER_PROCESSING:1 | 5/5 | 56.853 | 34.076 | 0.60 | 1930 |
| morphology_processing | MORPHOLOGY_PROCESSING:1 | 5/5 | 3.001 | 0.098 | 0.03 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:2 | 5/5 | 2.621 | 0.100 | 0.04 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:3 | 5/5 | 5.586 | 0.195 | 0.03 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:4 | 5/5 | 5.329 | 0.205 | 0.04 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:5 | 5/5 | 4.388 | 4.308 | 0.98 | 947 |
| morphology_processing | MORPHOLOGY_PROCESSING:6 | 5/5 | 4.586 | 4.070 | 0.89 | 987 |
| morphology_processing | MORPHOLOGY_PROCESSING:7 | 5/5 | 0.797 | 0.462 | 0.58 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:8 | 5/5 | 0.849 | 0.479 | 0.56 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:9 | 5/5 | 1.410 | 0.838 | 0.59 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:10 | 5/5 | 1.446 | 0.852 | 0.59 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:11 | 5/5 | 1.380 | 0.502 | 0.36 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:12 | 5/5 | 1.515 | 0.530 | 0.35 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:13 | 5/5 | 2.861 | 0.904 | 0.32 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:14 | 5/5 | 2.876 | 0.887 | 0.31 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:15 | 5/5 | 0.824 | 0.485 | 0.59 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:16 | 5/5 | 0.663 | 0.474 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:17 | 5/5 | 1.217 | 0.858 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:18 | 5/5 | 1.295 | 0.860 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:19 | 5/5 | 0.810 | 0.548 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:20 | 5/5 | 0.917 | 0.564 | 0.62 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:21 | 5/5 | 1.442 | 0.963 | 0.67 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:22 | 5/5 | 1.446 | 1.025 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:23 | 5/5 | 0.649 | 0.467 | 0.72 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:24 | 5/5 | 0.701 | 0.477 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:25 | 5/5 | 1.083 | 0.787 | 0.73 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:26 | 5/5 | 1.121 | 0.846 | 0.76 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:27 | 5/5 | 0.845 | 0.529 | 0.63 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:28 | 5/5 | 0.922 | 0.566 | 0.61 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:29 | 5/5 | 1.560 | 0.947 | 0.61 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:30 | 5/5 | 1.689 | 0.972 | 0.58 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:31 | 5/5 | 1.078 | 0.589 | 0.55 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:32 | 5/5 | 1.359 | 0.604 | 0.44 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:33 | 5/5 | 2.313 | 1.009 | 0.44 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:34 | 5/5 | 2.334 | 1.062 | 0.46 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:35 | 5/5 | 0.870 | 0.591 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:36 | 5/5 | 0.982 | 0.636 | 0.65 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:37 | 5/5 | 1.603 | 1.114 | 0.69 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:38 | 5/5 | 1.664 | 1.103 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:39 | 5/5 | 0.543 | 0.407 | 0.75 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:40 | 5/5 | 0.559 | 0.403 | 0.72 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:41 | 5/5 | 0.867 | 0.732 | 0.84 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:42 | 5/5 | 1.026 | 0.732 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:43 | 5/5 | 0.606 | 0.450 | 0.74 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:44 | 5/5 | 0.636 | 0.438 | 0.69 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:45 | 5/5 | 1.006 | 0.778 | 0.77 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:46 | 5/5 | 1.014 | 0.785 | 0.77 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:47 | 5/5 | 0.602 | 0.393 | 0.65 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:48 | 5/5 | 0.668 | 0.384 | 0.57 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:49 | 5/5 | 0.941 | 0.699 | 0.74 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:50 | 5/5 | 1.062 | 0.668 | 0.63 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:51 | 5/5 | 0.662 | 0.454 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:52 | 5/5 | 0.706 | 0.456 | 0.64 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:53 | 5/5 | 1.092 | 0.742 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:54 | 5/5 | 1.160 | 0.792 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:57 | 5/5 | 19.064 | 0.783 | 0.04 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:58 | 5/5 | 20.522 | 0.814 | 0.04 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:59 | 5/5 | 3.273 | 1.008 | 0.31 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:60 | 5/5 | 9.465 | 1.404 | 0.15 | 2 |
| multi_scale_retinex | IMAGE_ENHANCEMENT:6 | 4/4 | 136.830 | 78.228 | 0.57 | 1340 |
| noise_removal | NOISE_REMOVAL:1 | 5/5 | 1.798 | 1.046 | 0.58 | 604 |
| noise_removal | NOISE_REMOVAL:2 | 5/5 | 2.809 | 1.706 | 0.61 | 598 |
| noise_removal | NOISE_REMOVAL:3 | 5/5 | 18.750 | 23.938 | 1.28 | 588 |
| noise_removal | NOISE_REMOVAL:4 | 5/5 | 17.559 | 13.457 | 0.77 | 1126 |
| noise_removal | NOISE_REMOVAL:5 | 5/5 | 14.928 | 17.023 | 1.14 | 316 |
| noise_removal | NOISE_REMOVAL:7 | 5/5 | 1.597 | 0.754 | 0.47 | 252 |
| noise_removal | NOISE_REMOVAL:8 | 5/5 | 15.413 | 18.867 | 1.22 | 716 |
| noise_removal | NOISE_REMOVAL:9 | 5/5 | 3.004 | 1.513 | 0.50 | 315 |
| noise_removal | NOISE_REMOVAL:10 | 5/5 | 19.951 | 15.515 | 0.78 | 516 |
| noise_removal | NOISE_REMOVAL:11 | 5/5 | 48.019 | 25.706 | 0.54 | 725 |
| noise_removal | NOISE_REMOVAL:12 | 5/5 | 13.238 | 16.541 | 1.25 | 322 |
| noise_removal | NOISE_REMOVAL:13 | 5/5 | 4.616 | 5.053 | 1.09 | 416 |
| noise_removal | NOISE_REMOVAL:14 | 5/5 | 20.157 | 0.200 | 0.01 | 869 |
| noise_removal | NOISE_REMOVAL:15 | 5/5 | 84.707 | 81.454 | 0.96 | 575 |
| noise_removal | NOISE_REMOVAL:16 | 5/5 | 146.555 | 157.526 | 1.07 | 934 |
| noise_removal | NOISE_REMOVAL:17 | 5/5 | 11.454 | 12.563 | 1.10 | 710 |
| noise_removal | NOISE_REMOVAL:18 | 5/5 | 11.947 | 12.825 | 1.07 | 695 |
| noise_removal | NOISE_REMOVAL:19 | 5/5 | 14.717 | 12.908 | 0.88 | 545 |
| noise_removal | NOISE_REMOVAL:20 | 5/5 | 1.724 | 0.439 | 0.25 | 288 |
| noise_removal | NOISE_REMOVAL:21 | 5/5 | 32.339 | 19.779 | 0.61 | 521 |
| noise_removal | NOISE_REMOVAL:22 | 5/5 | 36.620 | 35.464 | 0.97 | 1201 |
| noise_removal | NOISE_REMOVAL:23 | 5/5 (c) | 23.453 | 17.391 | 0.74 | 586 |
| noise_removal | NOISE_REMOVAL:24 | 5/5 | 18.229 | 20.517 | 1.13 | 937 |
| noise_removal | NOISE_REMOVAL:25 | 5/5 | 16.779 | 18.030 | 1.07 | 924 |
| noise_removal | NOISE_REMOVAL:26 | 5/5 | 13.242 | 11.526 | 0.87 | 448 |
| noise_removal | NOISE_REMOVAL:27 | 5/5 | 36.365 | 18.511 | 0.51 | 447 |
| noise_removal | NOISE_REMOVAL:28 | 5/5 | 1.097 | 0.525 | 0.48 | 307 |
| noise_removal | NOISE_REMOVAL:29 | 5/5 | 2.858 | 3.118 | 1.09 | 336 |
| noise_removal | NOISE_REMOVAL:30 | 5/5 | 43.215 | 50.585 | 1.17 | 711 |
| noise_removal | NOISE_REMOVAL:31 | 5/5 | 41.553 | 47.995 | 1.16 | 602 |
| noise_removal | NOISE_REMOVAL:32 | 5/5 | 42.199 | 49.196 | 1.17 | 667 |
| noise_removal | NOISE_REMOVAL:33 | 5/5 | 42.272 | 48.180 | 1.14 | 596 |
| noise_removal | NOISE_REMOVAL:34 | 5/5 | 41.019 | 22.180 | 0.54 | 495 |
| noise_removal | NOISE_REMOVAL:35 | 5/5 | 5.803 | 6.013 | 1.04 | 479 |
| noise_removal | NOISE_REMOVAL:36 | 5/5 | 12.426 | 13.313 | 1.07 | 504 |
| noise_removal | NOISE_REMOVAL:37 | 5/5 | 11.475 | 11.782 | 1.03 | 521 |
| noise_removal | NOISE_REMOVAL:38 | 5/5 | 11.846 | 11.940 | 1.01 | 508 |
| noise_removal | NOISE_REMOVAL:39 | 5/5 | 3.988 | 2.272 | 0.57 | 399 |
| noise_removal | NOISE_REMOVAL:40 | 5/5 | 3.920 | 2.586 | 0.66 | 459 |
| noise_removal | NOISE_REMOVAL:41 | 5/5 | 3.936 | 2.764 | 0.70 | 462 |
| noise_removal | NOISE_REMOVAL:42 | 5/5 | 15.408 | 10.484 | 0.68 | 440 |
| noise_removal | NOISE_REMOVAL:43 | 5/5 | 4.178 | 1.208 | 0.29 | 446 |
| noise_removal | NOISE_REMOVAL:44 | 4/4 | 217.465 | 240.073 | 1.10 | 1791 |
| noise_removal | NOISE_REMOVAL:45 | 4/4 | 245.523 | 294.581 | 1.20 | 1539 |
| noise_removal | NOISE_REMOVAL:46 | 4/4 | 211.486 | 243.818 | 1.15 | 1482 |
| noise_removal | NOISE_REMOVAL:47 | 4/4 | 55.855 | 61.459 | 1.10 | 1001 |
| noise_removal | NOISE_REMOVAL:48 | 4/4 | 236.970 | 275.707 | 1.16 | 1900 |
| noise_removal | NOISE_REMOVAL:49 | 4/4 | 71.657 | 91.880 | 1.28 | 1369 |
| noise_removal | NOISE_REMOVAL:50 | 4/4 | 56.883 | 75.128 | 1.32 | 1311 |
| noise_removal | NOISE_REMOVAL:51 | 4/4 | 192.291 | 229.559 | 1.19 | 1607 |
| noise_removal | NOISE_REMOVAL:52 | 4/4 | 95.277 | 88.510 | 0.93 | 1422 |
| noise_removal | NOISE_REMOVAL:53 | 4/4 | 213.411 | 232.026 | 1.09 | 1706 |
| noise_removal | NOISE_REMOVAL:54 | 4/4 | 188.611 | 202.474 | 1.07 | 1587 |
| noise_removal | NOISE_REMOVAL:55 | 5/5 | 10.202 | 13.134 | 1.29 | 762 |
| noise_removal | NOISE_REMOVAL:56 | 5/5 | 5.167 | 6.798 | 1.32 | 765 |
| saliency_detection | SALIENCY_DETECTION:1 | 1/1 | 12.669 | 6.936 | 0.55 | 788 |
| saliency_detection | SALIENCY_DETECTION:3 | 4/4 | 31.361 | 13.908 | 0.44 | 1492 |
| saliency_detection | SALIENCY_DETECTION:4 | 4/4 | 29.016 | 12.236 | 0.42 | 1170 |
| ssim | IMAGE_QUALITY_ASSESSMENT:8 | 5/5 | 38.181 | 12.239 | 0.32 | 1509 |
| ssim | IMAGE_QUALITY_ASSESSMENT:9 | 5/5 | 52.219 | 15.706 | 0.30 | 1709 |
| stereo_adaptive_weight | STEREO_MATCHING:7 | 3/3 | 9406.765 | 1261.638 | 0.13 | 3064 |
| stereo_matching | STEREO_MATCHING:1 | 3/3 | 1487.157 | 218.022 | 0.15 | 835 |
| stereo_matching | STEREO_MATCHING:2 | 3/3 (c) | 244.851 | 53.855 | 0.22 | 1216 |
| stereo_matching | STEREO_MATCHING:3 | 3/3 | 104.056 | 11.182 | 0.11 | 864 |
| stereo_matching | STEREO_MATCHING:4 | 3/3 | 103.657 | 11.068 | 0.11 | 858 |
| stereo_matching | STEREO_MATCHING:5 | 3/3 | 101.503 | 10.067 | 0.10 | 867 |
| stereo_matching | STEREO_MATCHING:6 | 3/3 | 115.787 | 27.922 | 0.24 | 881 |
| template_matching | TEMPLATE_MATCHING:1 | 2/2 | 0.513 | 0.519 | 1.01 | 337 |
| template_matching | TEMPLATE_MATCHING:2 | 2/2 | 0.248 | 0.287 | 1.16 | 277 |
| variational_of | OPTICAL_FLOW:2 | 2/2 | 104.647 | 80.248 | 0.77 | 2896 |

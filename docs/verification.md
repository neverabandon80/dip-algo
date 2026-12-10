# Verification

How the port was compared with the original C++ program, and the results. Measured on 2026-12-08 and 2026-12-09.

## Summary

| | Total | Equal |
|---|---:|---:|
| Cases | 308 | 304 |
| Input sets | 1432 | 1428 |
| Compared outputs | 2246 | 2243 |

A case is one menu entry of the original program, an input set one case with one input. The input set that raises `ValueError` is not counted in the outputs. No comparison uses a tolerance.

The test suite (`pytest`) gives 3954 passed, 4 skipped and 8 xfailed, including 384 tests of the command line interface.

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

Ratio = Python time / C++ time. Of the 306 cases measured on the common input, 303 have a ratio of 1.5 or less and 249 of 1 or less. The median is 0.66, the minimum 0.0001 and the maximum 1.98.

The first call was measured in a new process with an empty Numba cache, so it includes compilation.

Notes on single ratios:

* DE_NOISING:1: the port processes one patch at a time, while the original stores all patches. The results are equal.
* IMAGE_ENHANCEMENT:25: the original runs a search whose result it never uses. The port omits it.
* IMAGE_QUALITY_ASSESSMENT: the C++ times include copying an image and drawing text. KLT_TRACKER:1 includes the conversion of work images to 0..255.
* The Python times of some cases include extra outputs that only the tests need.
* TEMPLATE_MATCHING: on the common input both images have the same size, so no search takes place. See the next table.

Cases above 1.5, with the range of six measurements:

| Case | Ratio | Range | Python ms |
|---|---:|---|---|
| IMAGE_ENHANCEMENT:5 | 1.98 | 0.93-1.98 | 0.29-0.44 |
| IMAGE_ENHANCEMENT:23 | 1.72 | 1.35-1.93 | 0.29-0.41 |
| CORNER_DETECTION:2 | 1.63 | 1.46-1.63 | 0.83-0.88 |

Cases measured on separate inputs. For the last two, the original program fails on the common input:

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
| [clahe](algorithms/clahe.md) | Numba | 1 | 1.28 | 1.28-1.28 | 952 |
| [color_constancy](algorithms/color_constancy.md) | Numba | 3 | 0.84 | 0.48-0.86 | 390 |
| [color_conversion](algorithms/color_conversion.md) | NumPy, Numba | 13 | 0.76 | 0.54-1.23 | 383 |
| [color_split_and_merge](algorithms/color_split_and_merge.md) | NumPy, Numba | 20 | 0.72 | 0.42-1.02 | 377 |
| [combined_local_global_of](algorithms/combined_local_global_of.md) | Numba | 1 | 0.74 | 0.74-0.74 | 3441 |
| [corner_detection](algorithms/corner_detection.md) | Numba | 2 | 1.42 | 1.21-1.63 | 1513 |
| [de_noising](algorithms/de_noising.md) | Numba | 1 | 0.20 | 0.20-0.20 | 1523 |
| [dehazing](algorithms/dehazing.md) | Numba | 1 | 0.02 | 0.02-0.02 | 895 |
| [distance_transform](algorithms/distance_transform.md) | Numba | 1 | 0.89 | 0.89-0.89 | 753 |
| [edge_detection](algorithms/edge_detection.md) | Numba | 31 | 0.39 | 0.06-1.27 | 4994 |
| [edge_preserving_smoothing](algorithms/edge_preserving_smoothing.md) | Numba | 4 | 0.82 | 0.24-1.35 | 603 |
| [exact_gaussian](algorithms/exact_gaussian.md) | Numba, numpy.fft | 1 | 0.21 | 0.21-0.21 | 2820 |
| [gaussian_convolution](algorithms/gaussian_convolution.md) | Numba, numpy.fft | 1 | 0.78 | 0.78-0.78 | 2262 |
| [histogram_distance](algorithms/histogram_distance.md) | Numba | 1 | 0.77 | 0.77-0.77 | 1051 |
| [hog_feature](algorithms/hog_feature.md) | NumPy | 1 | 0.05 | 0.05-0.05 | 14 |
| [image_binarization](algorithms/image_binarization.md) | Numba | 24 | 0.71 | 0.19-1.17 | 994 |
| [image_blurring](algorithms/image_blurring.md) | Numba | 4 | 0.76 | 0.15-0.84 | 234 |
| [image_effect](algorithms/image_effect.md) | Numba | 10 | 0.32 | 0.19-1.01 | 458 |
| [image_enhancement](algorithms/image_enhancement.md) | Numba | 18 | 0.53 | 0.03-1.98 | 862 |
| [image_enhancement_ipol](algorithms/image_enhancement_ipol.md) | Numba, numpy.fft | 11 | 0.39 | 0.00-1.72 | 3378 |
| [image_labeling](algorithms/image_labeling.md) | Numba, cv2 | 5 | 1.02 | 0.89-1.08 | 3272 |
| [image_processing](algorithms/image_processing.md) | NumPy, Numba | 4 | 0.34 | 0.12-1.20 | 1051 |
| [image_pyramid_generation](algorithms/image_pyramid_generation.md) | Numba | 1 | 0.22 | 0.22-0.22 | 175 |
| [image_quality_assessment](algorithms/image_quality_assessment.md) | Numba | 7 | 0.65 | 0.56-0.74 | 895 |
| [image_representation](algorithms/image_representation.md) | NumPy, Numba | 4 | 0.18 | 0.11-0.75 | 224 |
| [image_segmentation](algorithms/image_segmentation.md) | Numba | 1 | 0.73 | 0.73-0.73 | 3203 |
| [image_sharpening](algorithms/image_sharpening.md) | NumPy, Numba | 3 | 0.73 | 0.62-0.80 | 232 |
| [kanade_lucas_tomasi_tracker](algorithms/kanade_lucas_tomasi_tracker.md) | Numba, cv2 | 1 | 0.34 | 0.34-0.34 | 1920 |
| [local_binary_pattern](algorithms/local_binary_pattern.md) | Numba | 1 | 0.18 | 0.18-0.18 | 641 |
| [localized_contrast](algorithms/localized_contrast.md) | Numba | 1 | 0.62 | 0.62-0.62 | 1213 |
| [maximally_stable_extremal_regions](algorithms/maximally_stable_extremal_regions.md) | Numba | 1 | 0.72 | 0.72-0.72 | 1873 |
| [morphology_processing](algorithms/morphology_processing.md) | NumPy, Numba | 58 | 0.65 | 0.03-0.96 | 969 |
| [multi_scale_retinex](algorithms/multi_scale_retinex.md) | Numba | 1 | 0.58 | 0.58-0.58 | 1323 |
| [noise_removal](algorithms/noise_removal.md) | Numba | 55 | 1.04 | 0.01-1.46 | 1869 |
| [saliency_detection](algorithms/saliency_detection.md) | Numba, cv2 | 3 | 0.44 | 0.41-0.53 | 1473 |
| [ssim](algorithms/ssim.md) | Numba | 2 | 0.32 | 0.31-0.32 | 1747 |
| [stereo_adaptive_weight](algorithms/stereo_adaptive_weight.md) | Numba | 1 | 0.13 | 0.13-0.13 | 3022 |
| [stereo_matching](algorithms/stereo_matching.md) | Numba | 6 | 0.13 | 0.10-0.23 | 1235 |
| [template_matching](algorithms/template_matching.md) | Numba, cv2 | 2 | 1.07 | 1.04-1.10 | 323 |
| [variational_of](algorithms/variational_of.md) | Numba, cv2 | 1 | 0.72 | 0.72-0.72 | 2911 |

### By case

"Equal inputs" is the number of input sets with equal results / all input sets.

(b) Measured on a separate input. (c) Compared with a modified run of the original. (d) Part of an output is not compared. (e) See [Differences](#differences).

| Module | Case | Equal inputs | C++ ms | Python ms | Ratio | First call ms |
|---|---|---|---:|---:|---:|---:|
| blob_center_prediction | KALMAN_FILTER:1 | 4/4 | 1.87 | 0.59 | 0.31 (b) | 5000 |
| clahe | IMAGE_ENHANCEMENT:1 | 4/4 | 1.508 | 1.927 | 1.28 | 952 |
| color_constancy | COLOR_CONSTANCY:1 | 4/4 | 8.026 | 6.917 | 0.86 | 390 |
| color_constancy | COLOR_CONSTANCY:2 | 4/4 | 8.130 | 6.862 | 0.84 | 383 |
| color_constancy | COLOR_CONSTANCY:3 | 4/4 | 1.986 | 0.945 | 0.48 | 379 |
| color_conversion | COLOR_CONVERSION:1 | 4/4 | 0.715 | 0.391 | 0.55 | 268 |
| color_conversion | COLOR_CONVERSION:2 | 4/4 | 0.992 | 1.219 | 1.23 | 2 |
| color_conversion | COLOR_CONVERSION:4 | 4/4 | 4.834 | 3.901 | 0.81 | 382 |
| color_conversion | COLOR_CONVERSION:5 | 4/4 | 4.928 | 4.130 | 0.84 | 383 |
| color_conversion | COLOR_CONVERSION:6 | 4/4 | 6.705 | 3.927 | 0.59 | 364 |
| color_conversion | COLOR_CONVERSION:7 | 4/4 | 0.577 | 0.313 | 0.54 | 0 |
| color_conversion | COLOR_CONVERSION:8 | 4/4 | 0.924 | 0.810 | 0.88 | 265 |
| color_conversion | COLOR_CONVERSION:9 | 4/4 | 2.497 | 1.725 | 0.69 | 380 |
| color_conversion | COLOR_CONVERSION:10 | 4/4 | 2.089 | 1.830 | 0.88 | 329 |
| color_conversion | COLOR_CONVERSION:11 | 4/4 | 2.072 | 1.508 | 0.73 | 2 |
| color_conversion | COLOR_CONVERSION:12 | 4/4 | 3.330 | 2.456 | 0.74 | 372 |
| color_conversion | COLOR_CONVERSION:13 | 4/4 | 3.533 | 2.687 | 0.76 | 325 |
| color_conversion | COLOR_CONVERSION:14 | 4/4 | 2.071 | 1.787 | 0.86 | 321 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:1 | 4/4 | 2.460 | 1.644 | 0.67 | 266 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:2 | 4/4 | 10.020 | 8.489 | 0.85 | 333 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:3 | 4/4 | 1.052 | 0.523 | 0.50 | 1 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:4 | 4/4 | 1.436 | 0.602 | 0.42 | 1 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:5 | 4/4 | 6.190 | 4.933 | 0.80 | 324 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:6 | 4/4 | 5.059 | 4.107 | 0.81 | 303 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:7 | 4/4 | 2.003 | 1.273 | 0.64 | 313 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:8 | 4/4 | 1.972 | 1.243 | 0.63 | 300 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:9 | 4/4 | 1.903 | 1.475 | 0.78 | 312 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:10 | 4/4 | 18.202 | 18.576 | 1.02 | 355 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:11 | 4/4 | 12.415 | 11.931 | 0.96 | 377 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:12 | 4/4 | 2.749 | 2.120 | 0.77 | 297 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:13 | 4/4 | 2.080 | 1.153 | 0.55 | 309 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:14 | 4/4 | 1.971 | 1.332 | 0.68 | 312 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:15 | 4/4 | 2.778 | 1.729 | 0.62 | 297 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:16 | 4/4 | 2.463 | 1.463 | 0.59 | 264 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:17 | 4/4 | 8.038 | 7.409 | 0.92 | 366 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:18 | 4/4 | 2.555 | 1.135 | 0.44 | 282 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:19 | 4/4 | 11.439 | 10.496 | 0.92 | 332 |
| color_split_and_merge | COLOR_SPLIT_AND_MERGE:20 | 4/4 | 2.700 | 2.088 | 0.77 | 311 |
| combined_local_global_of | OPTICAL_FLOW:1 | 3/3 | 328.163 | 243.410 | 0.74 | 3441 |
| corner_detection | CORNER_DETECTION:2 | 3/3 | 0.542 | 0.883 | **1.63** | 1513 |
| corner_detection | CORNER_DETECTION:3 | 3/3 | 0.530 | 0.639 | 1.21 | 1348 |
| de_noising | DE_NOISING:1 | 4/4 | 2238.878 | 440.679 | 0.20 | 1523 |
| dehazing | DE_HAZING:1 | 1/1 | 446.412 | 10.228 | 0.02 | 895 |
| distance_transform | DISTANCE_TRANSFORM:1 | 5/5 | 5.351 | 4.780 | 0.89 | 753 |
| edge_detection | EDGE_DETECTION:4 | 5/5 | 27.494 | 19.136 | 0.70 | 770 |
| edge_detection | EDGE_DETECTION:6 | 5/5 (c) | 2.122 | 2.701 | 1.27 | 353 |
| edge_detection | EDGE_DETECTION:7 | 5/5 | 0.425 | 0.135 | 0.32 | 222 |
| edge_detection | EDGE_DETECTION:8 | 5/5 | 0.917 | 0.243 | 0.27 | 250 |
| edge_detection | EDGE_DETECTION:9 | 5/5 | 0.490 | 0.135 | 0.27 | 222 |
| edge_detection | EDGE_DETECTION:13 | 5/5 | 1.750 | 0.685 | 0.39 | 395 |
| edge_detection | EDGE_DETECTION:14 | 5/5 | 1.815 | 0.805 | 0.44 | 417 |
| edge_detection | EDGE_DETECTION:15 | 5/5 | 13.583 | 3.999 | 0.29 | 455 |
| edge_detection | EDGE_DETECTION:16 | 5/5 | 41.677 | 2.384 | 0.06 | 245 |
| edge_detection | EDGE_DETECTION:17 | 5/5 (c) | 3.544 | 3.213 | 0.91 | 262 |
| edge_detection | EDGE_DETECTION:18 | 5/5 | 1.208 | 0.241 | 0.20 | 699 |
| edge_detection | EDGE_DETECTION:19 | 5/5 | 1.421 | 0.593 | 0.42 | 279 |
| edge_detection | EDGE_DETECTION:20 | 5/5 (d) | 1.698 | 1.016 | 0.60 | 718 |
| edge_detection | EDGE_DETECTION:21 | 5/5 (d) | 3.069 | 1.456 | 0.47 | 686 |
| edge_detection | EDGE_DETECTION:22 | 5/5 | 1.189 | 0.302 | 0.25 | 288 |
| edge_detection | EDGE_DETECTION:23 | 5/5 | 0.533 | 0.035 | 0.07 | 279 |
| edge_detection | EDGE_DETECTION:26 | 4/5 (e) | 136.067 | 83.849 | 0.62 | 4994 |
| edge_detection | EDGE_DETECTION:27 | 5/5 | 4.109 | 4.843 | 1.18 | 1822 |
| edge_detection | EDGE_DETECTION:33 | 5/5 | 4.728 | 3.649 | 0.77 | 595 |
| edge_detection | EDGE_DETECTION:34 | 5/5 | 0.638 | 0.157 | 0.25 | 361 |
| edge_detection | EDGE_DETECTION:35 | 5/5 | 0.674 | 0.155 | 0.23 | 358 |
| edge_detection | EDGE_DETECTION:36 | 5/5 | 1.015 | 0.269 | 0.26 | 376 |
| edge_detection | EDGE_DETECTION:37 | 5/5 (d) | 1.651 | 0.911 | 0.55 | 723 |
| edge_detection | EDGE_DETECTION:38 | 5/5 (d) | 3.090 | 1.566 | 0.51 | 736 |
| edge_detection | EDGE_DETECTION:41 | 5/5 | 13.496 | 11.175 | 0.83 | 325 |
| edge_detection | EDGE_DETECTION:42 | 5/5 | 0.499 | 0.034 | 0.07 | 276 |
| edge_detection | EDGE_DETECTION:43 | 5/5 | 1.217 | 0.609 | 0.50 | 304 |
| edge_detection | EDGE_DETECTION:44 | 5/5 | 1.297 | 0.434 | 0.33 | 317 |
| edge_detection | EDGE_DETECTION:45 | 5/5 | 1.310 | 0.383 | 0.29 | 306 |
| edge_detection | EDGE_DETECTION:46 | 5/5 | 1.161 | 0.447 | 0.39 | 380 |
| edge_detection | EDGE_DETECTION:47 | 5/5 | 1.386 | 0.552 | 0.40 | 399 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:2 | 5/5 | 8.978 | 12.127 | 1.35 | 603 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:4 | 5/5 | 71.702 | 16.905 | 0.24 | 563 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:5 | 5/5 | 45.591 | 34.457 | 0.76 | 561 |
| edge_preserving_smoothing | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:6 | 5/5 | 145.302 | 127.732 | 0.88 | 514 |
| exact_gaussian | IMAGE_REPRESENTATION:24 | 5/5 (d) | 617.785 | 129.505 | 0.21 | 2820 |
| gaussian_convolution | IMAGE_REPRESENTATION:23 | 5/5 | 10.194 | 7.903 | 0.78 | 2262 |
| histogram_distance | IMAGE_QUALITY_ASSESSMENT:10 | 5/5 | 1.169 | 0.896 | 0.77 | 1051 |
| hog_feature | HOG_EXTRACTION:1 | 2/2 | 13.010 | 0.702 | 0.05 | 14 |
| image_binarization | IMAGE_BINARIZATION:1 | 5/5 | 4.028 | 4.714 | 1.17 | 755 |
| image_binarization | IMAGE_BINARIZATION:2 | 5/5 | 12.695 | 5.774 | 0.45 | 576 |
| image_binarization | IMAGE_BINARIZATION:3 | 5/5 | 43.559 | 47.807 | 1.10 | 580 |
| image_binarization | IMAGE_BINARIZATION:4 | 5/5 | 8.836 | 8.952 | 1.01 | 796 |
| image_binarization | IMAGE_BINARIZATION:5 | 5/5 | 0.300 | 0.199 | 0.66 | 589 |
| image_binarization | IMAGE_BINARIZATION:6 | 5/5 | 0.513 | 0.322 | 0.63 | 577 |
| image_binarization | IMAGE_BINARIZATION:7 | 5/5 | 0.298 | 0.197 | 0.66 | 552 |
| image_binarization | IMAGE_BINARIZATION:8 | 5/5 | 0.297 | 0.297 | 1.00 | 573 |
| image_binarization | IMAGE_BINARIZATION:9 | 5/5 | 0.982 | 0.865 | 0.88 | 683 |
| image_binarization | IMAGE_BINARIZATION:11 | 5/5 | 0.284 | 0.290 | 1.02 | 681 |
| image_binarization | IMAGE_BINARIZATION:12 | 5/5 | 0.162 | 0.038 | 0.23 | 346 |
| image_binarization | IMAGE_BINARIZATION:13 | 5/5 | 0.405 | 0.320 | 0.79 | 369 |
| image_binarization | IMAGE_BINARIZATION:15 | 5/5 | 0.273 | 0.263 | 0.96 | 384 |
| image_binarization | IMAGE_BINARIZATION:16 | 4/5 (e) | 0.273 | 0.102 | 0.37 | 361 |
| image_binarization | IMAGE_BINARIZATION:17 | 4/5 (e) | 0.176 | 0.034 | 0.19 | 171 |
| image_binarization | IMAGE_BINARIZATION:18 | 5/5 | 0.285 | 0.279 | 0.98 | 394 |
| image_binarization | IMAGE_BINARIZATION:19 | 5/5 | 0.168 | 0.073 | 0.44 | 0 |
| image_binarization | IMAGE_BINARIZATION:20 | 5/5 | 0.493 | 0.373 | 0.76 | 340 |
| image_binarization | IMAGE_BINARIZATION:21 | 5/5 | 0.175 | 0.034 | 0.19 | 0 |
| image_binarization | IMAGE_BINARIZATION:22 | 5/5 | 92.122 | 36.179 | 0.39 | 456 |
| image_binarization | IMAGE_BINARIZATION:23 | 5/5 | 4.154 | 4.341 | 1.04 | 994 |
| image_binarization | IMAGE_BINARIZATION:29 | 5/5 | 0.324 | 0.191 | 0.59 | 590 |
| image_binarization | IMAGE_BINARIZATION:31 | 5/5 | 0.313 | 0.275 | 0.88 | 451 |
| image_binarization | IMAGE_BINARIZATION:37 | 5/5 | 1.009 | 0.565 | 0.56 | 480 |
| image_blurring | IMAGE_BLURRING:1 | 5/5 | 2.334 | 1.806 | 0.77 | 227 |
| image_blurring | IMAGE_BLURRING:2 | 5/5 | 5.977 | 5.034 | 0.84 | 234 |
| image_blurring | IMAGE_BLURRING:3 | 5/5 | 2.319 | 1.744 | 0.75 | 227 |
| image_blurring | IMAGE_BLURRING:4 | 5/5 | 0.330 | 0.051 | 0.15 | 203 |
| image_effect | IMAGE_EFFECT:1 | 5/5 | 4.806 | 1.311 | 0.27 | 347 |
| image_effect | IMAGE_EFFECT:2 | 5/5 | 0.381 | 0.090 | 0.24 | 202 |
| image_effect | IMAGE_EFFECT:3 | 5/5 | 6.012 | 5.624 | 0.94 | 458 |
| image_effect | IMAGE_EFFECT:4 | 5/5 | 1.386 | 1.405 | 1.01 | 183 |
| image_effect | IMAGE_EFFECT:5 | 5/5 | 1.318 | 1.247 | 0.95 | 225 |
| image_effect | IMAGE_EFFECT:6 | 5/5 | 2.110 | 0.696 | 0.33 | 222 |
| image_effect | IMAGE_EFFECT:7 | 5/5 | 2.273 | 0.700 | 0.31 | 226 |
| image_effect | IMAGE_EFFECT:8 | 5/5 | 2.166 | 0.688 | 0.32 | 221 |
| image_effect | IMAGE_EFFECT:9 | 5/5 | 0.193 | 0.106 | 0.55 | 0 |
| image_effect | IMAGE_EFFECT:11 | 5/5 (c) | 7.308 | 1.367 | 0.19 | 262 |
| image_enhancement | IMAGE_ENHANCEMENT:3 | 5/5 | 0.288 | 0.376 | 1.31 | 686 |
| image_enhancement | IMAGE_ENHANCEMENT:4 | 5/5 | 0.449 | 0.299 | 0.67 | 619 |
| image_enhancement | IMAGE_ENHANCEMENT:5 | 5/5 | 0.222 | 0.440 | **1.98** | 513 |
| image_enhancement | IMAGE_ENHANCEMENT:7 | 5/5 | 0.490 | 0.305 | 0.62 | 600 |
| image_enhancement | IMAGE_ENHANCEMENT:8 | 5/5 | 0.269 | 0.298 | 1.11 | 617 |
| image_enhancement | IMAGE_ENHANCEMENT:9 | 5/5 | 0.563 | 0.142 | 0.25 | 327 |
| image_enhancement | IMAGE_ENHANCEMENT:10 | 5/5 | 0.693 | 0.181 | 0.26 | 518 |
| image_enhancement | IMAGE_ENHANCEMENT:11 | 5/5 | 0.286 | 0.377 | 1.32 | 744 |
| image_enhancement | IMAGE_ENHANCEMENT:12 | 5/5 | 0.307 | 0.371 | 1.21 | 624 |
| image_enhancement | IMAGE_ENHANCEMENT:13 | 5/5 | 1.416 | 0.181 | 0.13 | 522 |
| image_enhancement | IMAGE_ENHANCEMENT:14 | 5/5 | 2.288 | 0.178 | 0.08 | 410 |
| image_enhancement | IMAGE_ENHANCEMENT:15 | 5/5 | 5.669 | 0.170 | 0.03 | 411 |
| image_enhancement | IMAGE_ENHANCEMENT:16 | 5/5 | 0.431 | 0.292 | 0.68 | 704 |
| image_enhancement | IMAGE_ENHANCEMENT:17 | 5/5 | 0.366 | 0.304 | 0.83 | 688 |
| image_enhancement | IMAGE_ENHANCEMENT:18 | 3/3 | 3.654 | 1.592 | 0.44 | 748 |
| image_enhancement | IMAGE_ENHANCEMENT:19 | 4/4 | 7.788 | 1.797 | 0.23 | 862 |
| image_enhancement | IMAGE_ENHANCEMENT:20 | 5/5 | 0.113 | 0.009 | 0.08 | 0 |
| image_enhancement | IMAGE_ENHANCEMENT:31 | 5/5 | 0.507 | 0.173 | 0.34 | 498 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:22 | 5/5 | 27.163 | 0.405 | 0.01 | 389 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:23 | 5/5 | 0.222 | 0.382 | **1.72** | 743 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:24 | 4/4 | 2.328 | 0.903 | 0.39 | 2072 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:25 | 5/5 | 519.551 | 0.048 | 0.00 | 430 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:26 | 5/5 | 13.491 | 15.480 | 1.15 | 1328 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:27 | 5/5 | 69.507 | 10.399 | 0.15 | 1179 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:28 | 3/4 (e) | 202.522 | 35.337 | 0.17 | 1165 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:29 | 5/5 | 77.316 | 40.342 | 0.52 | 652 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:30 | 5/5 | 179.072 | 166.857 | 0.93 | 810 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:32 | 5/5 | 3800.393 | 1965.531 | 0.52 | 2858 |
| image_enhancement_ipol | IMAGE_ENHANCEMENT:34 | 5/5 | 139.925 | 54.668 | 0.39 | 3378 |
| image_labeling | IMAGE_LABELING:1 | 4/4 | 1.466 | 1.305 | 0.89 | 964 |
| image_labeling | IMAGE_LABELING:2 | 4/4 | 1.53 | 1.84 | 1.20 (b) | 760 |
| image_labeling | IMAGE_LABELING:3 | 5/5 | 1926.965 | 1881.248 | 0.98 | 3272 |
| image_labeling | IMAGE_LABELING:4 | 5/5 | 491.472 | 530.088 | 1.08 | 1520 |
| image_labeling | IMAGE_LABELING:5 | 4/4 | 3.977 | 4.210 | 1.06 | 1885 |
| image_processing | IMAGE_INTERPOLATION:1 | 5/5 | 7.913 | 3.521 | 0.45 | 4 |
| image_processing | IMAGE_INTERPOLATION:2 | 5/5 | 0.241 | 0.288 | 1.20 | 1051 |
| image_processing | ROI_EXTRACTION:1 | 5/5 | 0.038 | 0.005 | 0.12 | 0 |
| image_processing | ROI_EXTRACTION:2 | 5/5 | 0.267 | 0.063 | 0.23 | 0 |
| image_pyramid_generation | IMAGE_PYRAMID_GENERATION:1 | 1/1 | 0.120 | 0.026 | 0.22 | 175 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:1 | 5/5 | 0.824 | 0.507 | 0.61 | 630 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:2 | 5/5 | 0.754 | 0.435 | 0.58 | 654 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:3 | 5/5 | 0.785 | 0.443 | 0.56 | 654 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:4 | 5/5 | 0.995 | 0.719 | 0.72 | 768 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:5 | 5/5 | 0.814 | 0.527 | 0.65 | 714 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:6 | 5/5 (c) | 1.890 | 1.400 | 0.74 | 895 |
| image_quality_assessment | IMAGE_QUALITY_ASSESSMENT:7 | 5/5 | 0.952 | 0.634 | 0.67 | 712 |
| image_representation | IMAGE_REPRESENTATION:10 | 5/5 | 0.581 | 0.433 | 0.75 | 224 |
| image_representation | IMAGE_REPRESENTATION:11 | 5/5 | 0.614 | 0.112 | 0.18 | 0 |
| image_representation | IMAGE_REPRESENTATION:12 | 5/5 | 0.239 | 0.027 | 0.11 | 0 |
| image_representation | IMAGE_REPRESENTATION:13 | 5/5 | 0.264 | 0.048 | 0.18 | 0 |
| image_segmentation | IMAGE_SEGMENTATION:5 | 4/4 | 43.644 | 31.903 | 0.73 | 3203 |
| image_sharpening | IMAGE_SHARPENING:1 | 5/5 | 2.449 | 1.793 | 0.73 | 228 |
| image_sharpening | IMAGE_SHARPENING:2 | 5/5 | 3.234 | 2.014 | 0.62 | 232 |
| image_sharpening | IMAGE_SHARPENING:3 | 5/5 | 2.710 | 2.159 | 0.80 | 227 |
| kanade_lucas_tomasi_tracker | KLT_TRACKER:1 | 3/3 | 68.938 | 23.267 | 0.34 | 1920 |
| local_binary_pattern | IMAGE_REPRESENTATION:2 | 5/5 | 137.738 | 25.030 | 0.18 | 641 |
| localized_contrast | IMAGE_ENHANCEMENT:2 | 5/5 | 17.016 | 10.508 | 0.62 | 1213 |
| maximally_stable_extremal_regions | MSER_PROCESSING:1 | 5/5 | 56.853 | 41.137 | 0.72 | 1873 |
| morphology_processing | MORPHOLOGY_PROCESSING:1 | 5/5 | 3.001 | 0.098 | 0.03 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:2 | 5/5 | 2.621 | 0.104 | 0.04 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:3 | 5/5 | 5.586 | 0.206 | 0.04 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:4 | 5/5 | 5.329 | 0.197 | 0.04 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:5 | 5/5 | 4.388 | 4.196 | 0.96 | 947 |
| morphology_processing | MORPHOLOGY_PROCESSING:6 | 5/5 | 4.586 | 4.020 | 0.88 | 969 |
| morphology_processing | MORPHOLOGY_PROCESSING:7 | 5/5 | 0.797 | 0.472 | 0.59 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:8 | 5/5 | 0.849 | 0.469 | 0.55 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:9 | 5/5 | 1.410 | 0.835 | 0.59 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:10 | 5/5 | 1.446 | 0.845 | 0.58 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:11 | 5/5 | 1.380 | 0.498 | 0.36 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:12 | 5/5 | 1.515 | 0.533 | 0.35 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:13 | 5/5 | 2.861 | 0.887 | 0.31 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:14 | 5/5 | 2.876 | 0.936 | 0.33 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:15 | 5/5 | 0.824 | 0.474 | 0.58 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:16 | 5/5 | 0.663 | 0.485 | 0.73 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:17 | 5/5 | 1.217 | 0.875 | 0.72 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:18 | 5/5 | 1.295 | 0.886 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:19 | 5/5 | 0.810 | 0.537 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:20 | 5/5 | 0.917 | 0.568 | 0.62 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:21 | 5/5 | 1.442 | 0.951 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:22 | 5/5 | 1.446 | 1.030 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:23 | 5/5 | 0.649 | 0.446 | 0.69 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:24 | 5/5 | 0.701 | 0.477 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:25 | 5/5 | 1.083 | 0.783 | 0.72 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:26 | 5/5 | 1.121 | 0.840 | 0.75 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:27 | 5/5 | 0.845 | 0.526 | 0.62 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:28 | 5/5 | 0.922 | 0.567 | 0.61 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:29 | 5/5 | 1.560 | 0.978 | 0.63 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:30 | 5/5 | 1.689 | 0.974 | 0.58 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:31 | 5/5 | 1.078 | 0.556 | 0.52 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:32 | 5/5 | 1.359 | 0.580 | 0.43 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:33 | 5/5 | 2.313 | 1.049 | 0.45 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:34 | 5/5 | 2.334 | 1.050 | 0.45 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:35 | 5/5 | 0.870 | 0.606 | 0.70 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:36 | 5/5 | 0.982 | 0.631 | 0.64 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:37 | 5/5 | 1.603 | 1.106 | 0.69 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:38 | 5/5 | 1.664 | 1.140 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:39 | 5/5 | 0.543 | 0.399 | 0.74 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:40 | 5/5 | 0.559 | 0.395 | 0.71 | 0 |
| morphology_processing | MORPHOLOGY_PROCESSING:41 | 5/5 | 0.867 | 0.687 | 0.79 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:42 | 5/5 | 1.026 | 0.696 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:43 | 5/5 | 0.606 | 0.448 | 0.74 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:44 | 5/5 | 0.636 | 0.452 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:45 | 5/5 | 1.006 | 0.744 | 0.74 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:46 | 5/5 | 1.014 | 0.759 | 0.75 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:47 | 5/5 | 0.602 | 0.393 | 0.65 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:48 | 5/5 | 0.668 | 0.398 | 0.60 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:49 | 5/5 | 0.941 | 0.701 | 0.74 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:50 | 5/5 | 1.062 | 0.698 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:51 | 5/5 | 0.662 | 0.451 | 0.68 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:52 | 5/5 | 0.706 | 0.439 | 0.62 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:53 | 5/5 | 1.092 | 0.776 | 0.71 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:54 | 5/5 | 1.160 | 0.763 | 0.66 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:57 | 5/5 | 19.064 | 0.808 | 0.04 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:58 | 5/5 | 20.522 | 0.776 | 0.04 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:59 | 5/5 | 3.273 | 1.044 | 0.32 | 1 |
| morphology_processing | MORPHOLOGY_PROCESSING:60 | 5/5 | 9.465 | 1.460 | 0.15 | 2 |
| multi_scale_retinex | IMAGE_ENHANCEMENT:6 | 4/4 | 136.830 | 79.557 | 0.58 | 1323 |
| noise_removal | NOISE_REMOVAL:1 | 5/5 | 1.798 | 1.041 | 0.58 | 600 |
| noise_removal | NOISE_REMOVAL:2 | 5/5 | 2.809 | 1.638 | 0.58 | 572 |
| noise_removal | NOISE_REMOVAL:3 | 5/5 | 18.750 | 22.875 | 1.22 | 574 |
| noise_removal | NOISE_REMOVAL:4 | 5/5 | 17.559 | 12.517 | 0.71 | 1054 |
| noise_removal | NOISE_REMOVAL:5 | 5/5 | 14.928 | 16.120 | 1.08 | 309 |
| noise_removal | NOISE_REMOVAL:7 | 5/5 | 1.597 | 0.786 | 0.49 | 263 |
| noise_removal | NOISE_REMOVAL:8 | 5/5 | 15.413 | 19.032 | 1.23 | 702 |
| noise_removal | NOISE_REMOVAL:9 | 5/5 | 3.004 | 1.505 | 0.50 | 315 |
| noise_removal | NOISE_REMOVAL:10 | 5/5 | 19.951 | 15.281 | 0.77 | 518 |
| noise_removal | NOISE_REMOVAL:11 | 5/5 | 48.019 | 27.708 | 0.58 | 736 |
| noise_removal | NOISE_REMOVAL:12 | 5/5 | 13.238 | 15.623 | 1.18 | 307 |
| noise_removal | NOISE_REMOVAL:13 | 5/5 | 4.616 | 4.978 | 1.08 | 411 |
| noise_removal | NOISE_REMOVAL:14 | 5/5 | 20.157 | 0.197 | 0.01 | 837 |
| noise_removal | NOISE_REMOVAL:15 | 5/5 | 84.707 | 78.588 | 0.93 | 546 |
| noise_removal | NOISE_REMOVAL:16 | 5/5 | 146.555 | 157.784 | 1.08 | 888 |
| noise_removal | NOISE_REMOVAL:17 | 5/5 | 11.454 | 12.431 | 1.09 | 686 |
| noise_removal | NOISE_REMOVAL:18 | 5/5 | 11.947 | 13.315 | 1.11 | 721 |
| noise_removal | NOISE_REMOVAL:19 | 5/5 | 14.717 | 12.509 | 0.85 | 511 |
| noise_removal | NOISE_REMOVAL:20 | 5/5 | 1.724 | 0.445 | 0.26 | 296 |
| noise_removal | NOISE_REMOVAL:21 | 5/5 | 32.339 | 20.135 | 0.62 | 515 |
| noise_removal | NOISE_REMOVAL:22 | 5/5 | 36.620 | 34.732 | 0.95 | 1157 |
| noise_removal | NOISE_REMOVAL:23 | 5/5 (c) | 23.453 | 16.636 | 0.71 | 579 |
| noise_removal | NOISE_REMOVAL:24 | 5/5 | 18.229 | 20.561 | 1.13 | 904 |
| noise_removal | NOISE_REMOVAL:25 | 5/5 | 16.779 | 18.717 | 1.12 | 910 |
| noise_removal | NOISE_REMOVAL:26 | 5/5 | 13.242 | 10.998 | 0.83 | 437 |
| noise_removal | NOISE_REMOVAL:27 | 5/5 | 36.365 | 18.334 | 0.50 | 447 |
| noise_removal | NOISE_REMOVAL:28 | 5/5 | 1.097 | 0.499 | 0.45 | 285 |
| noise_removal | NOISE_REMOVAL:29 | 5/5 | 2.858 | 3.102 | 1.09 | 331 |
| noise_removal | NOISE_REMOVAL:30 | 5/5 | 43.215 | 47.706 | 1.10 | 699 |
| noise_removal | NOISE_REMOVAL:31 | 5/5 | 41.553 | 47.595 | 1.15 | 595 |
| noise_removal | NOISE_REMOVAL:32 | 5/5 | 42.199 | 50.183 | 1.19 | 623 |
| noise_removal | NOISE_REMOVAL:33 | 5/5 | 42.272 | 48.224 | 1.14 | 595 |
| noise_removal | NOISE_REMOVAL:34 | 5/5 | 41.019 | 20.758 | 0.51 | 465 |
| noise_removal | NOISE_REMOVAL:35 | 5/5 | 5.803 | 5.862 | 1.01 | 477 |
| noise_removal | NOISE_REMOVAL:36 | 5/5 | 12.426 | 13.718 | 1.10 | 517 |
| noise_removal | NOISE_REMOVAL:37 | 5/5 | 11.475 | 11.135 | 0.97 | 490 |
| noise_removal | NOISE_REMOVAL:38 | 5/5 | 11.846 | 12.520 | 1.06 | 512 |
| noise_removal | NOISE_REMOVAL:39 | 5/5 | 3.988 | 2.320 | 0.58 | 412 |
| noise_removal | NOISE_REMOVAL:40 | 5/5 | 3.920 | 2.493 | 0.64 | 433 |
| noise_removal | NOISE_REMOVAL:41 | 5/5 | 3.936 | 2.599 | 0.66 | 433 |
| noise_removal | NOISE_REMOVAL:42 | 5/5 | 15.408 | 10.301 | 0.67 | 421 |
| noise_removal | NOISE_REMOVAL:43 | 5/5 | 4.178 | 1.200 | 0.29 | 436 |
| noise_removal | NOISE_REMOVAL:44 | 4/4 | 217.465 | 246.419 | 1.13 | 1849 |
| noise_removal | NOISE_REMOVAL:45 | 4/4 | 245.523 | 291.793 | 1.19 | 1543 |
| noise_removal | NOISE_REMOVAL:46 | 4/4 | 211.486 | 225.887 | 1.07 | 1376 |
| noise_removal | NOISE_REMOVAL:47 | 4/4 | 55.855 | 57.682 | 1.03 | 959 |
| noise_removal | NOISE_REMOVAL:48 | 4/4 | 236.970 | 266.005 | 1.12 | 1869 |
| noise_removal | NOISE_REMOVAL:49 | 4/4 | 71.657 | 86.429 | 1.21 | 1307 |
| noise_removal | NOISE_REMOVAL:50 | 4/4 | 56.883 | 76.053 | 1.34 | 1334 |
| noise_removal | NOISE_REMOVAL:51 | 4/4 | 192.291 | 235.868 | 1.23 | 1631 |
| noise_removal | NOISE_REMOVAL:52 | 4/4 | 95.277 | 90.867 | 0.95 | 1372 |
| noise_removal | NOISE_REMOVAL:53 | 4/4 | 213.411 | 221.833 | 1.04 | 1594 |
| noise_removal | NOISE_REMOVAL:54 | 4/4 | 188.611 | 197.450 | 1.05 | 1617 |
| noise_removal | NOISE_REMOVAL:55 | 5/5 | 10.202 | 13.018 | 1.28 | 749 |
| noise_removal | NOISE_REMOVAL:56 | 5/5 | 5.167 | 7.543 | 1.46 | 748 |
| saliency_detection | SALIENCY_DETECTION:1 | 1/1 | 12.669 | 6.672 | 0.53 | 767 |
| saliency_detection | SALIENCY_DETECTION:3 | 4/4 | 31.361 | 13.663 | 0.44 | 1473 |
| saliency_detection | SALIENCY_DETECTION:4 | 4/4 | 29.016 | 12.035 | 0.41 | 1212 |
| ssim | IMAGE_QUALITY_ASSESSMENT:8 | 5/5 | 38.181 | 12.360 | 0.32 | 1546 |
| ssim | IMAGE_QUALITY_ASSESSMENT:9 | 5/5 | 52.219 | 16.343 | 0.31 | 1747 |
| stereo_adaptive_weight | STEREO_MATCHING:7 | 3/3 | 9406.765 | 1264.075 | 0.13 | 3022 |
| stereo_matching | STEREO_MATCHING:1 | 3/3 | 1487.157 | 219.920 | 0.15 | 825 |
| stereo_matching | STEREO_MATCHING:2 | 3/3 (c) | 244.851 | 54.454 | 0.22 | 1235 |
| stereo_matching | STEREO_MATCHING:3 | 3/3 | 104.056 | 10.639 | 0.10 | 832 |
| stereo_matching | STEREO_MATCHING:4 | 3/3 | 103.657 | 11.181 | 0.11 | 832 |
| stereo_matching | STEREO_MATCHING:5 | 3/3 | 101.503 | 10.027 | 0.10 | 858 |
| stereo_matching | STEREO_MATCHING:6 | 3/3 | 115.787 | 26.877 | 0.23 | 838 |
| template_matching | TEMPLATE_MATCHING:1 | 2/2 | 0.513 | 0.531 | 1.04 | 323 |
| template_matching | TEMPLATE_MATCHING:2 | 2/2 | 0.248 | 0.272 | 1.10 | 268 |
| variational_of | OPTICAL_FLOW:2 | 2/2 | 104.647 | 75.527 | 0.72 | 2911 |

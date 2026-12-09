# Image enhancement

`dip_algo.enhancement.image_enhancement` · [All algorithms](../../README.en.md#algorithms)

Histogram equalization, stretching and specification, point operations such as gamma and log, and two lighting compensations for color images.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_histogram_normalization_ver1` | Stretch between the 1 % histogram levels. | IMAGE_ENHANCEMENT:3 |
| `run_histogram_normalization_ver2` | `(gray + NORM_FACTOR) / ((max - min) / 128)`. | IMAGE_ENHANCEMENT:4 |
| `run_histogram_equalization` | Global histogram equalization. | IMAGE_ENHANCEMENT:5 |
| `run_histogram_specification` | Histogram specification. | IMAGE_ENHANCEMENT:12 |
| `run_histogram_hyperbolization` | Histogram hyperbolization. | IMAGE_ENHANCEMENT:7 |
| `run_histogram_expansion` | Linear expansion between clipped percentiles. | IMAGE_ENHANCEMENT:8 |
| `run_image_sharpening_using_spatial_mask` | 3x3 mask sharpening. | IMAGE_ENHANCEMENT:9 |
| `run_histogram_stretching` | Min/max stretching to 0..255. | IMAGE_ENHANCEMENT:10 |
| `run_auto_contrast` | Min/max contrast normalization. | IMAGE_ENHANCEMENT:31 |
| `run_histogram_stretching_using_end_in_search` | End-in search stretching. | IMAGE_ENHANCEMENT:11 |
| `run_log_transformation` | `255 / log(1 + max) * log(1 + gray)`. | IMAGE_ENHANCEMENT:13 |
| `run_power_law_transformation` | `255 * (gray / 255) ** gamma` in C `float`. | IMAGE_ENHANCEMENT:14 |
| `run_gamma_correction` | `255 * (gray / 255) ** (1 / gamma) + 0.5`. | IMAGE_ENHANCEMENT:15 |
| `run_histogram_smoothing_using_gaussian_weighted_mask` | Equalization with a Gaussian-smoothed histogram. | IMAGE_ENHANCEMENT:16 |
| `run_histogram_smoothing_using_local_arithmetic_averaging` | Equalization with a box-smoothed histogram. | IMAGE_ENHANCEMENT:17 |
| `run_lighting_compensation_using_reference_white` | Reference-white color compensation. | IMAGE_ENHANCEMENT:18 |
| `run_adaptive_lighting_compenstation` | Adaptive lighting compensation on normalized RGB. | IMAGE_ENHANCEMENT:19 |
| `make_negative_image` | `255 - gray`. | IMAGE_ENHANCEMENT:20 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.image_enhancement.<function>)`).

### Function notes

**`run_histogram_specification`**: Original quirk: the desired histogram is the image's own.

**`run_auto_contrast`**: The same arithmetic as `run_histogram_stretching` (the values are already within
0..255, so the saturation of this version has no effect).

**`run_lighting_compensation_using_reference_white`**: Each channel is scaled so that its mean over the brightest pixels becomes 255.

## Example

```python
import cv2
from dip_algo.enhancement.image_enhancement import ImageEnhancementConfig, run_gamma_correction, run_histogram_equalization

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("equalized.png", run_histogram_equalization(image))
cv2.imwrite("gamma.png", run_gamma_correction(image, ImageEnhancementConfig()))
```

## Parameters

### `ImageEnhancementConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `NORM_FACTOR` | int | `50` | Offset added to the gray value by normalization ver. 2 (from code). |
| `C_VAL` | float | `0.2` | Constant of histogram hyperbolization (header comment: range [0, 1] in the paper). Must not be 0 (from code: divisor). |
| `SHARPENING_MASK_TYPE` | one of [1, 2, 3] | `1` | 3x3 sharpening mask (header comment: 1 to 3; from code: 1 4-neighbor, 2 1/-2/5 mask, 3 8-neighbor). |
| `LOW_PERCENTAGE` | int | `3` | Percentage of pixels below the lower end-in threshold (from code). |
| `HIGH_PERCENTAGE` | int | `3` | Percentage of pixels above the upper end-in threshold (from code). |
| `GAMMA_VALUE_POWER_LAW` | float | `2.5` | Exponent of the power-law transformation (from code). |
| `GAMMA_VALUE_CORRECTION` | float | `0.2` | Gamma; the exponent is its inverse (header; from code). |
| `SIGMA_STD_DEV` | float | `1.2` | Standard deviation of the Gaussian histogram mask (header comment). |
| `LOCAL_MASK_SIZE` | int | `3` | Size of the averaging histogram mask (header comment). Odd (from code: the sum always has `2 * (size // 2) + 1` terms). |
| `PERCENT_CLIP` | float | `2.0` | Percentage of pixels clipped at each end by histogram expansion (from code: [0, 50]). |
| `REFERENCE_WHITE_THRESHOLD` | int | `100` | Minimum number of reference-white pixels (constant in the function, from code). |
| `REFERENCE_WHITE_TOP_PERCENT` | float | `0.6` | Fraction of the luma range that counts as reference white (constant in the function, from code; source comment: about 0.3 by day, 0.65 at night, 0.05 in the paper). |
| `MIN_SCALE_FACTOR` | float | `0.8` | Lower bound of the adaptive lighting gains (constant in the function, from the paper according to the source comment). |
| `MAX_SCALE_FACTOR` | float | `1.2` | Upper bound of the adaptive lighting gains (constant in the function, from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Normalization ver. 1 maps to 0..254 inside the bounds (`(255 - 1) * ...`) and leaves the
  destination buffer untouched (0 here) when both bounds coincide.
* The two histogram-smoothing functions equalize with the cdf of the smoothed histogram;
  the outermost bins of the smoothed histogram are never written (0), and the original
  `Round` truncates (it compares `x - x` with 0.5).
* Histogram specification uses the image's own histogram as the desired one (rounded vs
  truncated cumulative sums).
* Adaptive lighting compensation stores `SAT_UCHAR(float expression)` into a (signed) `char`:
  values above 255 become 127, the result of GCC's constant folding of `(char)255.0f` (platform
  dependent; 255 was intended).
* Divisions by zero on constant or black images (10, 11, 13, 31, 4, 19) give inf/NaN, which
  convert to 0 (GCC, x86-64).

## Differences and limits

* Reference white: with fewer than 100 reference-white pixels the original frees its buffer,
  keeps using it and frees it again (crash); the port raises `ValueError`.
* Adaptive lighting compensation: black pixels (R+G+B = 0) leave the original's `malloc`'ed
  maps unwritten; they are defined as 0 here (counted as black, as the code intends).

## Implementation

Numba loops mirroring the C code and its floating-point types and operation
order (no fastmath, IEEE division). The original calls no OpenCV processing function.
Code-shape change that keeps every value identical: point operations the original evaluates
for every pixel (stretching, log, power law, gamma, auto contrast, the per-channel gains of
18 and 19) are evaluated once per gray level and applied as a 256-entry table.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_ENHANCEMENT:3 | 5/5 | 0.288 | 0.376 | 1.31 | 686 |
| IMAGE_ENHANCEMENT:4 | 5/5 | 0.449 | 0.299 | 0.67 | 619 |
| IMAGE_ENHANCEMENT:5 | 5/5 | 0.222 | 0.440 | **1.98** | 513 |
| IMAGE_ENHANCEMENT:7 | 5/5 | 0.490 | 0.305 | 0.62 | 600 |
| IMAGE_ENHANCEMENT:8 | 5/5 | 0.269 | 0.298 | 1.11 | 617 |
| IMAGE_ENHANCEMENT:9 | 5/5 | 0.563 | 0.142 | 0.25 | 327 |
| IMAGE_ENHANCEMENT:10 | 5/5 | 0.693 | 0.181 | 0.26 | 518 |
| IMAGE_ENHANCEMENT:11 | 5/5 | 0.286 | 0.377 | 1.32 | 744 |
| IMAGE_ENHANCEMENT:12 | 5/5 | 0.307 | 0.371 | 1.21 | 624 |
| IMAGE_ENHANCEMENT:13 | 5/5 | 1.416 | 0.181 | 0.13 | 522 |
| IMAGE_ENHANCEMENT:14 | 5/5 | 2.288 | 0.178 | 0.08 | 410 |
| IMAGE_ENHANCEMENT:15 | 5/5 | 5.669 | 0.170 | 0.03 | 411 |
| IMAGE_ENHANCEMENT:16 | 5/5 | 0.431 | 0.292 | 0.68 | 704 |
| IMAGE_ENHANCEMENT:17 | 5/5 | 0.366 | 0.304 | 0.83 | 688 |
| IMAGE_ENHANCEMENT:18 | 3/3 | 3.654 | 1.592 | 0.44 | 748 |
| IMAGE_ENHANCEMENT:19 | 4/4 | 7.788 | 1.797 | 0.23 | 862 |
| IMAGE_ENHANCEMENT:20 | 5/5 | 0.113 | 0.009 | 0.08 | 0 |
| IMAGE_ENHANCEMENT:31 | 5/5 | 0.507 | 0.173 | 0.34 | 498 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `run_histogram_hyperbolization`: "Image Enhancement by Histogram Hyperbolization"
* `run_histogram_smoothing_using_local_arithmetic_averaging`: Sonka M., Hlavac V., and Boyle R. (1998) "Image Processing, Analysis, and Machine Vision (Second Edition)" Thompson-Engineering
* `run_lighting_compensation_using_reference_white`: R. L. Hsu, M.Abodel-Mottaleb, A. K. Jain. "Face Detection In Colour Images", IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 24, no. 5, pp. 696-706, (2002).

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

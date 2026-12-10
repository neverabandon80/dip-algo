# Edge detection

`dip_algo.edges_features.edge_detection` · [All algorithms](../../README.en.md#algorithms)

A collection of gradient, template and difference operators. Every function takes a gray image and returns one or several edge images of the same size.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_nevatia_edge_detection` | Nevatia-Babu edge detector. | EDGE_DETECTION:4 |
| `run_dog_edge_detection` | Difference-of-Gaussian edge detector. | EDGE_DETECTION:6 |
| `run_gradient_edge_detection` | First-difference gradient. | EDGE_DETECTION:7 |
| `run_prewitt_edge_detection` | Prewitt edge magnitude `\|Gy\| + \|Gx\|` saturated. | EDGE_DETECTION:8 |
| `run_roberts_edge_detection` | Roberts cross on the upper-left / upper-right diagonals, `\|d45\| + \|d135\|` saturated. | EDGE_DETECTION:9 |
| `run_frei_chen_edge_detection` | Frei-Chen gradient magnitude (weights `sqrt(2)`, C `float`), saturated. | EDGE_DETECTION:13 |
| `run_scharr_edge_detection` | Scharr (3, 10, 3) gradient magnitude `sqrtf(hor^2 + ver^2)`, saturated. | EDGE_DETECTION:14 |
| `run_compass_edge_detection` | Compass edge detector (`RunCompassEdgeDetection` + `Get*Comapss`, case 15). | EDGE_DETECTION:15 |
| `run_range_edge_detection` | Range edge detector. | EDGE_DETECTION:16 |
| `run_homogeneity_edge_detection` | Homogeneity operator: maximum absolute difference between a pixel and its 3x3 neighbors (with the original's bound test, see the module docstring). | EDGE_DETECTION:17 |
| `run_difference_edge_detection` | Difference operator: maximum absolute difference of the four opposite neighbor pairs that pass the original's bound tests. | EDGE_DETECTION:18 |
| `run_line_edge_detection` | Line detector: 3x3 line mask of direction `LINE_DEGREE_TYPE` (0, 45, 90, 135 degrees), saturated, one-pixel border 0. | EDGE_DETECTION:19 |
| `run_horizontal_and_vertical_gradient_detection` | Central differences. | EDGE_DETECTION:23 |
| `detect_gradient_two_methods` | Horizontal/vertical gradients with a 3-pixel or 2-pixel stencil. | EDGE_DETECTION:42 |
| `run_edge_detection_using_fast_dog` | DoG approximated as (3x3 binomial Gaussian) - (5x5 Gaussian) on integers. | EDGE_DETECTION:33 |
| `run_45_diagonal_sobel_edge_detection` | 45-degree ("/") Sobel magnitude, saturated. | EDGE_DETECTION:34 |
| `run_135_diagonal_sobel_edge_detection` | 135-degree ("\\") Sobel magnitude, saturated. | EDGE_DETECTION:35 |
| `run_45_and_135_diagonal_sobel_edge_detection` | `\|d45\| + \|d135\|` diagonal Sobel magnitude, saturated. | EDGE_DETECTION:36 |
| `make_normalized_diagonal_sobel_edge_map` | Normalized diagonal Sobel map. | EDGE_DETECTION:37 |
| `make_normalized_45_and_135_sobel_edge_map` | Separately normalized 45 / 135 degree Sobel maps. | EDGE_DETECTION:38 |
| `make_normalized_sobel_edge_map` | `sqrtf(dx^2 + dy^2)` normalized to 0..255 by the interior minimum/maximum, all zero when they are equal. | EDGE_DETECTION:20 |
| `make_normalized_horizontal_and_vertical_sobel_edge_map` | Separately normalized Sobel maps. | EDGE_DETECTION:21 |
| `make_horizontal_and_vertical_sobel_edge_map` | Saturated Sobel responses. | EDGE_DETECTION:22 |
| `show_gradient_magnitude_and_histogram_bins` | Gradient channels of Integral Channel Features. | EDGE_DETECTION:41 |
| `only_vertical_and_horizontal_enhanced_sobel_edge_detection` | Thresholded Sobel edges without and with suppression of diagonal edges. | EDGE_DETECTION:43 |
| `pure_vertical_sobel_edge_detection` | Thresholded vertical edges. | EDGE_DETECTION:44 |
| `pure_horizontal_sobel_edge_detection` | Thresholded horizontal edges. | EDGE_DETECTION:45 |
| `pure_vertical_sobel_edge_detection1` | Vertical edges stronger than both diagonal responses. | EDGE_DETECTION:46 |
| `pure_horizontal_sobel_edge_detection1` | Horizontal edges stronger than both diagonal responses. | EDGE_DETECTION:47 |
| `run_classic_edge_detectors` | Six classic edge detectors (`RunClassicEdgeDetectors` and helpers, case 26). | EDGE_DETECTION:26 |
| `run_adaptive_edge_detection` | Adaptive threshold edge detection (`RunAdaptiveEdgeDetection` and helpers, case 27). | EDGE_DETECTION:27 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.edge_detection.<function>)`).

### Function notes

**`run_nevatia_edge_detection`**: Maximum absolute response of six 5x5 directional masks (0..150 degrees, coefficients
scaled by 0.01, C `float`), normalized to 0..255 by the interior minimum/maximum.

**`run_dog_edge_detection`**: Correlates the image with a zero-mean `DOG_SIZE` x `DOG_SIZE` DoG kernel (C
`double`) for every pixel from `DOG_SIZE // 2` to the last row/column and stores
the low byte of the truncated sum (see the module docstring for the original's
kernel exponent and for out-of-image reads).

**`run_gradient_edge_detection`**: `|I(y+1, x) - I(y, x)| + |I(y, x+1) - I(y, x)|` saturated, one-pixel border 0.

**`run_compass_edge_detection`**: Maximum response of the eight masks of `COMPASS_TYPE` (Prewitt, Kirsch, Robinson
3/5-level) on the 3x3 window whose top-left corner is the output pixel (positions
`y < H - 3`, `x < W - 3`), saturated.

**`run_range_edge_detection`**: Maximum minus minimum of the `MASK_HEIGHT` x `MASK_WIDTH` window whose top-left
corner is the output pixel (positions `y < H - MASK_HEIGHT`, `x < W - MASK_WIDTH`).
The original quick-sorts the window and reads both ends; `max - min` is the same
integer.

**`run_edge_detection_using_fast_dog`**: Separable `[1 2 1]` (sum / 16, `>> 4`) and `[1 3 4 3 1]` (sum / 144) filters that
skip taps outside the image, difference saturated to 0..255.

**`make_normalized_diagonal_sobel_edge_map`**: `sqrtf(d45^2 + d135^2)` (C `float`) normalized to 0..255 by the interior
minimum/maximum (all zero when they are equal).

**`run_classic_edge_detectors`**: First order (Roberts, Prewitt, Sobel; normalized operators, gradient magnitude
thresholded at `CLASSIC_THRESHOLD` times its maximum), second order (Marr-Hildreth
with a Gaussian kernel followed by a 3x3 Laplacian, Marr-Hildreth with a LoG kernel;
zero crossings whose jump exceeds `CLASSIC_THRESHOLD_ZC_*` times the maximum absolute
Laplacian) and Haralick's cubic-facet detector (`CLASSIC_RHOZERO`). All in C
`float` with the original's padded convolutions.

**`run_adaptive_edge_detection`**: The image is blurred (3x3 mean), downsized by 2, a gradient magnitude and a
magnitude-weighted local threshold image are computed and blurred at half size,
upscaled, and pixels whose magnitude exceeds a global threshold (half the standard
deviation of the image) are classified against the local threshold; finally edge
pixels (0) next to a 255 pixel are kept. Output 0 = edge, 255 = background.

## Example

```python
import cv2
from dip_algo.edges_features.edge_detection import run_prewitt_edge_detection

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", run_prewitt_edge_detection(image))
```

## Parameters

### `EdgeDetectionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `DOG_THRESHOLD` | float | `5.0` | Zero-crossing threshold of the DoG detector (from code). Has no effect: the original compares `unsigned char` pixels with `-DOG_THRESHOLD` (from code). |
| `DOG_SIGMA_1` | float | `1.0` | Sigma of the first Gaussian of the DoG kernel (from code). |
| `DOG_SIGMA_2` | float | `3.0` | Sigma of the second Gaussian of the DoG kernel (from code). |
| `DOG_SIZE` | int | `3` | Size of the square DoG kernel (from code). Positive odd (an even size writes past the original's kernel array). |
| `COMPASS_TYPE` | one of [1, 2, 3, 4] | `1` | Compass mask set (header comment: 1 Prewitt, 2 Kirsch, 3 Robinson 3-level, 4 Robinson 5-level). |
| `MASK_WIDTH` | int | `3` | Width of the range detector's window (header comment: sets the range of the detector). >= 1. |
| `MASK_HEIGHT` | int | `3` | Height of the range detector's window (header comment). >= 1. |
| `LINE_DEGREE_TYPE` | one of [1, 2, 3, 4] | `1` | Direction of the line detector (header comment: 1 0 degrees, 2 45 degrees, 3 90 degrees, 4 135 degrees). |
| `CLASSIC_PADDING_METHOD` | one of [0, 1] | `1` | Boundary handling of the classic detectors' convolutions: 0 zero padding, 1 reflection (function-local constant, from code). With 1 the image must be at least `kernel size - 1` pixels in both dimensions. |
| `CLASSIC_THRESHOLD` | float | `0.1` | Threshold of the Roberts / Prewitt / Sobel detectors as a fraction of the maximum gradient magnitude (function-local constant, from code). |
| `CLASSIC_SIGMA_G` | float | `1.2` | Sigma of the Gaussian kernel of the Marr-Hildreth (Gaussian) detector (function-local constant; code comment "Gaussian kernel's std dev."). |
| `CLASSIC_KSIZE_G` | int | `5` | Size of that Gaussian kernel (function-local constant; code comment "kernel size"). Positive odd. |
| `CLASSIC_THRESHOLD_ZC_G` | float | `0.15` | Zero-crossing threshold of the Marr-Hildreth (Gaussian) detector as a fraction of the maximum absolute Laplacian (function-local constant; code comment "threshold for zero-crossing"). |
| `CLASSIC_SIGMA_LOG` | float | `1.2` | Sigma of the LoG kernel of the Marr-Hildreth (LoG) detector (function-local constant; code comment "Gaussian kernel's std dev."). |
| `CLASSIC_KSIZE_LOG` | int | `9` | Size of the LoG kernel (function-local constant; code comment "kernel size"). Positive odd. |
| `CLASSIC_THRESHOLD_ZC_LOG` | float | `0.15` | Zero-crossing threshold of the Marr-Hildreth (LoG) detector (function-local constant; code comment "threshold for zero-crossing"). |
| `CLASSIC_RHOZERO` | float | `0.4` | Threshold `rho_0` of the Haralick detector (function-local constant; code comment "threshold"). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `detect_gradient_two_methods` | `method` | one of [0, 1] | `0` | 0 = `[-1 0 1]` (`\|I(y-1, x) - I(y+1, x)\|`, `\|I(y, x-1) - I(y, x+1)\|`), 1 = `[-1 1]` (difference with the upper / left neighbor). The driver uses 0. |
| `only_vertical_and_horizontal_enhanced_sobel_edge_detection` | `threshold` | int | `250` | A pixel is 255 if its response is larger (driver value 250). |
| `pure_vertical_sobel_edge_detection` | `threshold` | int | `250` | A pixel is 255 if its response is larger (driver value 250). |
| `pure_horizontal_sobel_edge_detection` | `threshold` | int | `250` | A pixel is 255 if its response is larger (driver value 250). |
| `pure_vertical_sobel_edge_detection1` | `threshold` | int | `250` | A pixel is 255 if its response is larger (driver value 250). |
| `pure_horizontal_sobel_edge_detection1` | `threshold` | int | `250` | A pixel is 255 if its response is larger (driver value 250). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Output pixels the original never writes keep the zero-initialized destination buffer (0
here): the one-pixel border of the 3x3 detectors, the two-pixel border of Nevatia-Babu
(which normalizes over the whole frame: its border reads the zeroed work buffer), the
first `DOG_SIZE // 2` rows/columns of the DoG detector, and the last 3 rows/columns
(compass) or `MASK_HEIGHT`/`MASK_WIDTH` rows/columns (range), whose results are
anchored at the top-left corner of the mask.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* DoG kernel: the exponent is `-(i*i*j*j)` (product instead of `i*i + j*j`), the sum
  is converted to `unsigned char` without saturation (low byte of the truncated value),
  and no threshold is applied (the zero-crossing test compares an `unsigned char` with
  `-DOG_THRESHOLD`).
* Homogeneity detector: the column bound tests `x + i` instead of `x + j`, so the
  first/last column reads the neighboring row's last/first pixel (and, at the image's first
  and last pixel, one byte outside the image, see below).
* Normalized maps (Nevatia-Babu, 20, 21, 37, 38): the min/max search uses `if (v >= max) ... else
  if (v < min)`, so the first value only updates the maximum; 21 and 38 divide by
  `max - min` without the zero test of 20 and 37 (`inf`/NaN -> 0).
* Classic detectors: the last Haralick mask has `5540` where the symmetric value is
  `-5540`; the original frees the Marr-Hildreth (LoG) result twice instead of the
  Haralick result (no effect on the outputs).
* Adaptive detector: the original writes its upscaled threshold image into the caller's
  input buffer; this port works on a copy (see "Differences").

## Differences and limits

* Out-of-image reads are defined as 0: the DoG detector reads up to
  `DOG_SIZE // 2` rows past the end of the image for its last output rows, and the
  homogeneity detector reads the byte before the first and the byte after the last pixel
  (heap contents in the original). For the comparison, a special run executes the original on a copy of the
  image surrounded by zeros; the port matches that output exactly.
* The never-written borders of the float work maps of 20, 21, 37 and 38 (`malloc`, read when the
  whole frame is normalized) are defined as 0; the one-pixel border band of those outputs
  is not compared by the tests.
* `run_adaptive_edge_detection` does not overwrite its input (outputs are returned,
  arguments are not written).
* No size limit from the original's fixed 720x480 work buffers (Nevatia-Babu and the fast
  DoG): the port sizes them from the input.
* Conditions under which the original asserts or reads/writes outside its buffers raise
  `ValueError`: images smaller than `kernel size - 1` for the classic
  detectors with reflection padding, the sizes listed in
  `run_adaptive_edge_detection`, `COMPASS_TYPE` / `LINE_DEGREE_TYPE` / `method`
  outside the asserted ranges, and even or non-positive kernel sizes.

## Implementation

Every per-pixel loop is a Numba kernel mirroring the C loop and its
floating-point precision and operation order (`float` -> float32, `double` ->
float64, no fastmath; kernels that divide use `error_model="numpy"`, IEEE division as in
C). The DoG and classic-detector kernel tables are computed with Python `math.exp` /
`math.sqrt` (the same libm as the original). The original calls no OpenCV processing
function, so no cv2 is used. Code-shape changes that keep every value identical: the
range detector takes `max - min` of the mask instead of quick-sorting it and reading
both ends (exact integer reduction); `Convolution2D` of the classic detectors
fills each output pixel row by row instead of column by column (every output pixel is
computed independently with the original tap order); the difference operator computes
interior rows (where all four bound tests pass) in a branch-free row loop (same integer
maximum); the DoG detector skips the out-of-image test for rows whose taps are all inside
the image (same sums in the same order) and omits the original's second loop, which can
never change a pixel (it tests `unsigned char < -DOG_THRESHOLD`).

Conversions of floats to integers follow the reference build (GCC, x86-64):
`(unsigned char)` / `(int)` use a 32-bit `cvttss2si`/`cvttsd2si` (NaN and
out-of-range -> `INT_MIN`, low byte 0) and the `(unsigned)` cast of `SAT_UCHAR` a
64-bit one (low 32 bits).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| EDGE_DETECTION:4 | 5/5 | 27.494 | 19.136 | 0.70 | 770 |
| EDGE_DETECTION:6 | 5/5 (c) | 2.122 | 2.701 | 1.27 | 353 |
| EDGE_DETECTION:7 | 5/5 | 0.425 | 0.135 | 0.32 | 222 |
| EDGE_DETECTION:8 | 5/5 | 0.917 | 0.243 | 0.27 | 250 |
| EDGE_DETECTION:9 | 5/5 | 0.490 | 0.135 | 0.27 | 222 |
| EDGE_DETECTION:13 | 5/5 | 1.750 | 0.685 | 0.39 | 395 |
| EDGE_DETECTION:14 | 5/5 | 1.815 | 0.805 | 0.44 | 417 |
| EDGE_DETECTION:15 | 5/5 | 13.583 | 3.999 | 0.29 | 455 |
| EDGE_DETECTION:16 | 5/5 | 41.677 | 2.384 | 0.06 | 245 |
| EDGE_DETECTION:17 | 5/5 (c) | 3.544 | 3.213 | 0.91 | 262 |
| EDGE_DETECTION:18 | 5/5 | 1.208 | 0.241 | 0.20 | 699 |
| EDGE_DETECTION:19 | 5/5 | 1.421 | 0.593 | 0.42 | 279 |
| EDGE_DETECTION:20 | 5/5 (d) | 1.698 | 1.016 | 0.60 | 718 |
| EDGE_DETECTION:21 | 5/5 (d) | 3.069 | 1.456 | 0.47 | 686 |
| EDGE_DETECTION:22 | 5/5 | 1.189 | 0.302 | 0.25 | 288 |
| EDGE_DETECTION:23 | 5/5 | 0.533 | 0.035 | 0.07 | 279 |
| EDGE_DETECTION:26 | 4/5 (e) | 136.067 | 83.849 | 0.62 | 4994 |
| EDGE_DETECTION:27 | 5/5 | 4.109 | 4.843 | 1.18 | 1822 |
| EDGE_DETECTION:33 | 5/5 | 4.728 | 3.649 | 0.77 | 595 |
| EDGE_DETECTION:34 | 5/5 | 0.638 | 0.157 | 0.25 | 361 |
| EDGE_DETECTION:35 | 5/5 | 0.674 | 0.155 | 0.23 | 358 |
| EDGE_DETECTION:36 | 5/5 | 1.015 | 0.269 | 0.26 | 376 |
| EDGE_DETECTION:37 | 5/5 (d) | 1.651 | 0.911 | 0.55 | 723 |
| EDGE_DETECTION:38 | 5/5 (d) | 3.090 | 1.566 | 0.51 | 736 |
| EDGE_DETECTION:41 | 5/5 | 13.496 | 11.175 | 0.83 | 325 |
| EDGE_DETECTION:42 | 5/5 | 0.499 | 0.034 | 0.07 | 276 |
| EDGE_DETECTION:43 | 5/5 | 1.217 | 0.609 | 0.50 | 304 |
| EDGE_DETECTION:44 | 5/5 | 1.297 | 0.434 | 0.33 | 317 |
| EDGE_DETECTION:45 | 5/5 | 1.310 | 0.383 | 0.29 | 306 |
| EDGE_DETECTION:46 | 5/5 | 1.161 | 0.447 | 0.39 | 380 |
| EDGE_DETECTION:47 | 5/5 | 1.386 | 0.552 | 0.40 | 399 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(c) The original reads memory it did not set, so the port is compared with a run of the original in which that memory is 0.

(d) Part of the output depends on unset memory in the original and is not compared.

(e) One small input differs; see [verification](../verification.md#differences).

## References

Cited in the comments of the original program:

* `run_nevatia_edge_detection`: http://iris.usc.edu/Outlines/papers/1980/nevatia-babu-cgip-80.pdf
* `run_classic_edge_detectors`: "A Review of Classic Edge Detectors", IPOL (http://www.ipol.im/pub/pre/35)
* `only_vertical_and_horizontal_enhanced_sobel_edge_detection`: "Robust Vehicle Detection Through Multidimensional Classification for On Board Video Based Systems"
* `pure_vertical_sobel_edge_detection1`: "Edge based segmentation for pedestrian detection using NIR camera"

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

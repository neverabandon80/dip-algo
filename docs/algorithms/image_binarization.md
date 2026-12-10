# Image binarization

`dip_algo.segmentation.image_binarization` · [All algorithms](../../README.en.md#algorithms)

Global methods choose one threshold for the image and set the pixels above it to 255. Local methods (Sauvola, Niblack, Bernsen, Phansalkar, ...) choose one threshold per pixel from its neighborhood.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_integral_sauvola` | Sauvola local thresholding with integral images. | IMAGE_BINARIZATION:1 |
| `run_integral_phansalkar` | Phansalkar local thresholding with integral images. | IMAGE_BINARIZATION:4 |
| `run_bernsen` | Bernsen local thresholding. | IMAGE_BINARIZATION:2 |
| `run_niblack` | Niblack local thresholding: `T = m + k * s` of the window. | IMAGE_BINARIZATION:3 |
| `find_threshold_based_on_gray_level_histogram` | Otsu threshold. | - |
| `run_otsu` | Otsu binarization. | IMAGE_BINARIZATION:5 |
| `run_fixed_thresholding` | Fixed thresholding: `src > threshold` -> 255, else 0. | IMAGE_BINARIZATION:21 |
| `find_threshold_based_on_minimum_error` | Kittler-Illingworth minimum error threshold. | - |
| `run_kittler` | Kittler-Illingworth minimum error binarization. | IMAGE_BINARIZATION:6 |
| `find_threshold_based_on_iterative_selection` | Ridler-Calvard iterative selection threshold. | - |
| `run_ridler` | Ridler-Calvard binarization. | IMAGE_BINARIZATION:7 |
| `find_threshold_based_on_moment_preserving` | Tsai moment-preserving threshold. | - |
| `run_tsai` | Tsai moment-preserving binarization. | IMAGE_BINARIZATION:8 |
| `find_threshold_based_on_fuzzy_measure_minimization` | Huang-Wang fuzzy entropy threshold. | - |
| `run_huang` | Huang-Wang fuzzy thresholding. | IMAGE_BINARIZATION:9 |
| `find_threshold_based_on_minimum_cross_entropy` | Li-Tam iterative minimum cross entropy threshold. | - |
| `run_li` | Li-Tam minimum cross entropy binarization. | IMAGE_BINARIZATION:11 |
| `find_threshold_based_on_maximum_entropy_correlation` | Yen maximum correlation threshold. | - |
| `run_yen` | Yen binarization. | IMAGE_BINARIZATION:12 |
| `find_threshold_based_on_entropy_maximization` | Kapur-Sahoo-Wong maximum entropy threshold. | - |
| `find_threshold_based_on_renyi_entropy` | Renyi entropy threshold. | - |
| `run_kapur` | Kapur entropy binarization. | IMAGE_BINARIZATION:13 |
| `run_anjos` | Anjos-Shahbazkia balanced histogram thresholding. | IMAGE_BINARIZATION:15 |
| `find_threshold_based_on_intermodes` | Prewitt-Mendelsohn intermodes threshold. | - |
| `run_prewitt` | Prewitt-Mendelsohn intermodes binarization. | IMAGE_BINARIZATION:16 |
| `find_threshold_based_on_mean` | Glasbey mean threshold. | - |
| `run_glasbey` | Glasbey mean binarization. | IMAGE_BINARIZATION:17 |
| `find_threshold_based_on_ptile` | Doyle p-tile threshold. | - |
| `run_doyle` | Doyle p-tile binarization. | IMAGE_BINARIZATION:18 |
| `find_threshold_based_on_triangle` | Zack triangle threshold. | - |
| `run_zack` | Zack triangle binarization. | IMAGE_BINARIZATION:19 |
| `find_threshold_based_on_entropy_information` | Shanbhag information-measure threshold. | - |
| `run_shanbhag` | Shanbhag binarization. | IMAGE_BINARIZATION:20 |
| `run_hysteresis_thresholding` | Hysteresis thresholding. | IMAGE_BINARIZATION:22 |
| `run_thresholding_using_savakis` | Savakis adaptive thresholding. | IMAGE_BINARIZATION:23 |
| `run_modified_otsu_thresholding` | Modified Otsu: threshold `(T + 255) / 2`. | IMAGE_BINARIZATION:29 |
| `run_thresholding_based_local_block_mean` | Local block mean thresholding. | IMAGE_BINARIZATION:31 |
| `run_thresholding_using_local_mean` | Local mean comparison (`RunThresholdingUsingLocalMean`, zbar QR binarizer). | IMAGE_BINARIZATION:37 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.segmentation.image_binarization.<function>)`).

### Function notes

**`run_integral_sauvola`**: `T = m * (1 + k * (s / R - 1))` over a `SAUVOLA_WINDOW_SIZE` window clipped at
the image border; pixels above `T` become 255.

**`run_integral_phansalkar`**: `T = m * (1 + p * exp(-q * m) + k * (s / r - 1))` with the raw (not normalized)
local mean `m` as in the original.

**`run_bernsen`**: `T = (min + max) / 2` of the window; low-contrast windows (`max - min <
BERNSEN_CONTRAST_THRESHOLD`) are classified by `T >= 128`. Border pixels without a
full window stay 0.

**`run_niblack`**: Border pixels without a full window stay 0.

**`find_threshold_based_on_maximum_entropy_correlation`, `find_threshold_based_on_entropy_maximization`, `find_threshold_based_on_renyi_entropy`, `find_threshold_based_on_mean`, `find_threshold_based_on_entropy_information`**: Original quirk: the first 256 pixel values are used as the histogram.

**`find_threshold_based_on_intermodes`**: Original quirk: the first 256 pixel values are used as the histogram. When the
histogram is not bimodal after `ITER_NUM` smoothings the original prints a message
and returns -1.

**`find_threshold_based_on_triangle`**: Original quirk: the first 256 pixel values are used as the histogram (the original
reverses them in place and restores them afterwards).

**`run_hysteresis_thresholding`**: Pixels above `HIGH_THRESHOLD_INTENSITY` are seeds; pixels above
`LOW_THRESHOLD_INTENSITY` are added while they touch an object pixel (raster-order
in-place passes until nothing changes).

**`run_thresholding_using_savakis`**: A global threshold splits each window into background and foreground; the pixel is
compared with the mean of the two class means. Border pixels stay 0.

**`run_thresholding_based_local_block_mean`**: Original quirk: the mean of the `BLOCK_SIZE` window starting at (row, col) is
compared with and written to pixel (row + cen, col + cen), `cen = (BLOCK_SIZE+1)/2`
(for odd sizes one past the window center); rows/columns `< rows - BLOCK_SIZE`
only. `BLOCK_SIZE` defaults to 2, the macro's effective value in the build.

**`run_thresholding_using_local_mean`**: A pixel is 255 when it is darker than the window mean minus 3 (window `2**k`
of about 1/8 of the image side, 16..128). The unsigned C arithmetic never wraps for
8-bit inputs, so int64 is used.

## Example

```python
import cv2
from dip_algo.segmentation.image_binarization import ImageBinarizationConfig, find_threshold_based_on_gray_level_histogram, run_integral_sauvola, run_otsu

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
print("Otsu threshold:", find_threshold_based_on_gray_level_histogram(image))
cv2.imwrite("otsu.png", run_otsu(image))
cv2.imwrite("sauvola.png", run_integral_sauvola(image, ImageBinarizationConfig()))
```

## Parameters

### `ImageBinarizationConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `SAUVOLA_WINDOW_SIZE` | int | `31` | Local window size of Sauvola; positive and odd (header comment). |
| `SAUVOLA_K_VAL` | float | `0.85` | Sauvola k, 0.05 to 0.95: how much of the edges of foreground objects counts as part of the object (header comment). C `float` (from code). |
| `SAUVOLA_R_VAL` | int | `128` | Sauvola dynamic range R of the standard deviation (header comment). |
| `BERNSEN_WINDOW_SIZE` | int | `7` | Local window size of Bernsen; positive and odd (header comment). |
| `BERNSEN_CONTRAST_THRESHOLD` | int | `15` | Local contrast threshold of Bernsen; positive (header comment). |
| `NIBLACK_WINDOW_SIZE` | int | `15` | Local window size of Niblack; positive and odd (header comment). |
| `NIBLACK_K_VAL` | float | `0.2` | Niblack k, same meaning as Sauvola's (header comment). C `double` (from code). |
| `PHANSALKAR_WINDOW_SIZE` | int | `15` | Local window size of Phansalkar, odd (from code). |
| `PHANSALKAR_P` | int | `2` | Phansalkar p in `m * (1 + p * exp(-q * m) + k * (s / r - 1))`, int (from code). |
| `PHANSALKAR_Q` | int | `10` | Phansalkar q of the same formula, int (from code). |
| `PHANSALKAR_K_VAL` | float | `0.25` | Phansalkar k of the same formula, C `double` (from code). |
| `PHANSALKAR_R_VAL` | int | `128` | Phansalkar r of the same formula, int (from code). |
| `KAPUR_ENTROPY_METHOD` | one of [1, 2] | `1` | 1 = entropy maximization, 2 = Renyi entropy (header comment). |
| `ITER_NUM` | int | `10000` | Maximum smoothing iterations of the Prewitt intermodes method (header comment: iterations to find the threshold). |
| `LOW_THRESHOLD_INTENSITY` | int | `64` | Low threshold of the hysteresis thresholding (from code). |
| `HIGH_THRESHOLD_INTENSITY` | int | `127` | High threshold of the hysteresis thresholding (from code). |
| `BACKGROUND_PERCENTAGE` | float | `50.0` | Share of background pixels of the Doyle p-tile method, percent (header comment). C `float` (from code). |
| `BLOCK_SIZE` | int | `2` | Window size of the local block mean thresholding (from code). The header defines 9, but `HOGFeatureConfig.h` (included later through `AlgoSetting.h`) redefines the macro as 2, which is the value the original build uses; the default reproduces the build. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_fixed_thresholding` | `threshold` | int | required | Any int threshold (negative -> all 255, >= 255 -> all 0). |
| `run_thresholding_using_savakis` | `window_size` | int | required | Window size (odd). |
| `run_thresholding_using_savakis` | `global_thresholding_types` | one of [1, 2, 3, 4, 5, 6, 7, 8] | required | Global threshold: 1 Otsu, 2 Kittler, 3 Ridler, 4 Tsai, 5 Huang, 6 Li, 7 Yen, 8 Kapur (maximum entropy). |
| `run_thresholding_using_local_mean` | `use_inverse` | one of [0, 1] | `0` | 1 inverts the result. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Every `run_*` function takes a uint8 gray image of shape (H, W) and returns the uint8
result image of the same shape (0 / 255). Pixels the original never writes are 0 (the
driver's result buffer is zero-filled on a fresh run). `find_threshold_*` functions return the global threshold
the matching `run_*` function applies with `run_fixed_thresholding`.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Sauvola / Phansalkar: the squared integral image never receives pixel (0, 0); its
  `int` entries wrap for large images (differences stay exact modulo 2**32).
* Yen, Kapur (both entropy methods), Prewitt (intermodes), Glasbey (mean), Zack
  (triangle) and Shanbhag use the FIRST 256 PIXELS of the image as their "histogram"
  instead of a histogram. For images with fewer than 256 pixels the original reads past
  the image into the driver's zero-filled 720x480 frame buffer; this port pads with 0.
* Hysteresis: the neighbor test only looks at the up, up-left, right and down-right
  neighbors.
* Local block mean: `BLOCK_SIZE` is 2 in the build (macro redefined by
  `HOGFeatureConfig.h`); the mean of the window starting at (row, col) is written at
  (row + cen, col + cen) with `cen = (BLOCK_SIZE + 1) / 2` (for odd sizes one past
  the window center), and only for `row < H - BLOCK_SIZE`, `col < W - BLOCK_SIZE`.

## Implementation

Per-pixel window loops (Sauvola, Bernsen, Niblack, Phansalkar, Savakis,
hysteresis, local means) are
Numba loops mirroring the C code; the 256-bin histogram methods are small Numba
functions that keep the original precision (C `float` -> float32, `double` ->
float64), the overload of every libm call (`sqrt`/`log`/`exp` of a `float` are
the float versions in the reference build) and the operation order. Integer overflow of
C `int` is reproduced with explicit 32-bit wrapping where it can occur (Sauvola /
Phansalkar squared integral image). Window minima/maxima and integer
window sums (Bernsen, Savakis, local block mean) are
computed separably, which gives exactly the C results because they do not depend on the
evaluation order; all floating-point accumulations keep the C order. No OpenCV is used
(the original does not use it either).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_BINARIZATION:1 | 5/5 | 4.028 | 5.161 | 1.28 | 856 |
| IMAGE_BINARIZATION:2 | 5/5 | 12.695 | 5.890 | 0.46 | 623 |
| IMAGE_BINARIZATION:3 | 5/5 | 43.559 | 49.046 | 1.13 | 603 |
| IMAGE_BINARIZATION:4 | 5/5 | 8.836 | 9.256 | 1.05 | 882 |
| IMAGE_BINARIZATION:5 | 5/5 | 0.300 | 0.198 | 0.66 | 663 |
| IMAGE_BINARIZATION:6 | 5/5 | 0.513 | 0.326 | 0.64 | 608 |
| IMAGE_BINARIZATION:7 | 5/5 | 0.298 | 0.204 | 0.68 | 672 |
| IMAGE_BINARIZATION:8 | 5/5 | 0.297 | 0.217 | 0.73 | 610 |
| IMAGE_BINARIZATION:9 | 5/5 | 0.982 | 0.835 | 0.85 | 804 |
| IMAGE_BINARIZATION:11 | 5/5 | 0.284 | 0.226 | 0.80 | 757 |
| IMAGE_BINARIZATION:12 | 5/5 | 0.162 | 0.037 | 0.23 | 372 |
| IMAGE_BINARIZATION:13 | 5/5 | 0.405 | 0.315 | 0.78 | 380 |
| IMAGE_BINARIZATION:15 | 5/5 | 0.273 | 0.280 | 1.03 | 426 |
| IMAGE_BINARIZATION:16 | 4/5 (e) | 0.273 | 0.108 | 0.40 | 380 |
| IMAGE_BINARIZATION:17 | 4/5 (e) | 0.176 | 0.036 | 0.20 | 179 |
| IMAGE_BINARIZATION:18 | 5/5 | 0.285 | 0.203 | 0.71 | 431 |
| IMAGE_BINARIZATION:19 | 5/5 | 0.168 | 0.078 | 0.47 | 0 |
| IMAGE_BINARIZATION:20 | 5/5 | 0.493 | 0.408 | 0.83 | 410 |
| IMAGE_BINARIZATION:21 | 5/5 | 0.175 | 0.034 | 0.19 | 0 |
| IMAGE_BINARIZATION:22 | 5/5 | 92.122 | 38.449 | 0.42 | 552 |
| IMAGE_BINARIZATION:23 | 5/5 | 4.154 | 4.528 | 1.09 | 1077 |
| IMAGE_BINARIZATION:29 | 5/5 | 0.324 | 0.194 | 0.60 | 658 |
| IMAGE_BINARIZATION:31 | 5/5 | 0.313 | 0.305 | 0.97 | 570 |
| IMAGE_BINARIZATION:37 | 5/5 | 1.009 | 0.580 | 0.57 | 552 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(e) One small input differs; see [verification](../verification.md#differences).

## References

Cited in the comments of the original program:

* `run_integral_sauvola`: "Efficient Implementation of Local Adaptive Thresholding Techniques Using Integral Images", SPIE 2008
* `run_bernsen`: Bernsen J. (1986) "Dynamic Thresholding of Grey-Level Images" Proc. of the 8th Int. Conf. on Pattern Recognition, pp. 1251-1255
* `run_niblack`: Niblack W. (1986) "An introduction to Digital Image Processing" Prentice-Hall
* `run_otsu`: N. Otsu,"A threshold selection method from gray level histograms," IEEE Trans. Syst. Man Cybern. SMC-9, 62-66(1979).
* `run_kittler`: J. Kittler and J. Illingworth, "Minimum error thresholding." Pattern Recogn. 19, 41-47(1986).
* `run_ridler`: Ridler T.W. and Calvard S. (1978) "Picture Thresholding Using an Iterative Selection Method" IEEE Trans. on System, Man and Cybernetics SMC-8(8): 630-632
* `run_tsai`: Tsai W.H. (1985) "Moment-Preserving Thresholding: A New Approach" Graphical Models and Image Processing, 29(3): 377-393
* `run_huang`: Huang L.-K. and Wang M.-J.J. (1995) "Image Thresholding by Minimizing the Measures of Fuzziness" Pattern Recognition, 28(1): 41-51
* `run_li`: Li C.H. and Tam P.K.S. (1998) "An Iterative Algorithm for Minimum Cross Entropy Thresholding" Pattern Recognition Letters, 18(8): 771-776
* `run_yen`: Yen J.C., Chang F.J., and Chang S. (1995) "A New Criterion for Automatic Multilevel Thresholding" IEEE Trans. on Image Processing, 4(3): 370-378
* `run_kapur`: Kapur J.N., Sahoo P.K., and Wong A.K.C. (1985) "A New Method for Gray-Level Picture Thresholding Using the Entropy of the Histogram" Graphical Models and Image Processing, 29(3): 273-285
* `run_anjos`: A. Anjos and H. Shahbazkia. Bi-Level Image Thresholding - A Fast Method. BIOSIGNALS 2008. Vol:2. P:70-76.
* `run_prewitt`: J. M. S. Prewitt and M. L. Mendelsohn, "The analysis of cell images," in Annals of the New York Academy of Sciences, vol. 128, pp. 1035-1053, 1966.
* `run_glasbey`: C. A. Glasbey, "An analysis of histogram-based thresholding algorithms," CVGIP: Graphical Models and Image Processing, vol. 55, pp. 532-537, 1993.
* `run_doyle`: W. Doyle, "Operation useful for similarity-invariant pattern recognition," Journal of the Association for Computing Machinery, vol. 9,pp. 259-267, 1962.
* `run_zack`: Zack, G. W., Rogers, W. E. and Latt, S. A., 1977, Automatic Measurement of Sister Chromatid Exchange Frequency, Journal of Histochemistry and Cytochemistry 25 (7), pp. 741-753
* `run_shanbhag`: Shanhbag A.G. (1994) "Utilization of Information Measure as a Means of Image Thresholding" Graphical Models and Image Processing, 56(5): 414-419
* `run_thresholding_using_savakis`: Savakis A.E. (1998) "Adaptive Document Image Thresholding Using Foreground and Background Clustering" Proc. of the IEEE Int. Conf. on Image Processing, 3: 785-789

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

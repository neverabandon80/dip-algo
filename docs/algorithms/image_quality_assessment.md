# Image quality assessment

`dip_algo.metrics.image_quality_assessment` · [All algorithms](../../README.en.md#algorithms)

Full-reference quality scores of two gray images of the same size.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `assess_quality_using_psnr` | Peak signal-to-noise ratio in dB. | IMAGE_QUALITY_ASSESSMENT:1 |
| `assess_quality_using_mse` | Mean squared error. | IMAGE_QUALITY_ASSESSMENT:2 |
| `assess_quality_using_rmse` | Root mean squared error. | IMAGE_QUALITY_ASSESSMENT:3 |
| `assess_quality_using_ncc` | Absolute normalized cross correlation. | IMAGE_QUALITY_ASSESSMENT:4 |
| `assess_quality_using_zncc` | Negated zero-mean normalized cross correlation. | IMAGE_QUALITY_ASSESSMENT:5 |
| `make_normalized_intensity_map` | Gray levels stretched to 0..255. | - |
| `make_normalized_sobel_edge_map` | Sobel magnitude stretched to 0..255. | IMAGE_QUALITY_ASSESSMENT:6 |
| `assess_quality_using_mse_based_on_normalized_multi_features` | Sum of the mean squared errors of the normalized gray levels and of the normalized Sobel magnitudes. | IMAGE_QUALITY_ASSESSMENT:6 |
| `assess_quality_using_mad` | Mean of absolute differences. | IMAGE_QUALITY_ASSESSMENT:7 |
| `assess_quality_using_sad` | Sum of absolute differences, a float32 sum. | IMAGE_QUALITY_ASSESSMENT:7 |
| `assess_quality_using_ssd` | Sum of squared differences, a float32 sum. | IMAGE_QUALITY_ASSESSMENT:7 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.metrics.image_quality_assessment.<function>)`).

### Function notes

**`make_normalized_sobel_edge_map`**: The magnitude of border pixels counts as 0 (uninitialized in the original).

## Example

```python
import cv2
from dip_algo.metrics.image_quality_assessment import assess_quality_using_psnr, assess_quality_using_zncc

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
print("PSNR", assess_quality_using_psnr(ref, tar))
print("ZNCC", assess_quality_using_zncc(ref, tar))  # closer to -1 is more similar
```

## Parameters

None: the functions take only images.

## Details

Every `assess_*` function takes two uint8 gray images of the same shape (H, W) and returns the
score the original computes, as the original's C `float` (float32):

  1 `assess_quality_using_psnr`, 2 `assess_quality_using_mse`,
  3 `assess_quality_using_rmse`, 4 `assess_quality_using_ncc`,
  5 `assess_quality_using_zncc`,
  6 `assess_quality_using_mse_based_on_normalized_multi_features`,
  7 `assess_quality_using_mad`, `assess_quality_using_sad`,
  `assess_quality_using_ssd`

The driver compares the half-size image with its 5x5 Gaussian
(`filtering.noise_removal.run_5by5_gaussian_filtering`) and draws the score on a copy of the input; the drawing is not ported. SSIM (cases 8, 9) is in `metrics.ssim`,
the histogram distances (case 10) in `metrics.histogram_distance`.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* The minimum search of the normalization is the `else` branch of the maximum search, so a value
  that raises the maximum is never a minimum. A constant image keeps the initial minimum 10000
  and becomes 255 everywhere.
* Float32 sums over many pixels lose precision (NCC and ZNCC differ in the last digits).

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package; pass the already reduced images.

The 1-pixel border of the edge map of case 6 is never written
(uninitialized heap memory enters the score); the port uses 0.

## Implementation

Numba loops in the original's precision and summation order (float32 sums are order
dependent; no fastmath). No OpenCV.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_QUALITY_ASSESSMENT:1 | 5/5 | 0.824 | 0.534 | 0.65 | 670 |
| IMAGE_QUALITY_ASSESSMENT:2 | 5/5 | 0.754 | 0.441 | 0.58 | 658 |
| IMAGE_QUALITY_ASSESSMENT:3 | 5/5 | 0.785 | 0.442 | 0.56 | 659 |
| IMAGE_QUALITY_ASSESSMENT:4 | 5/5 | 0.995 | 0.754 | 0.76 | 790 |
| IMAGE_QUALITY_ASSESSMENT:5 | 5/5 | 0.814 | 0.529 | 0.65 | 731 |
| IMAGE_QUALITY_ASSESSMENT:6 | 5/5 (c) | 1.890 | 1.443 | 0.76 | 918 |
| IMAGE_QUALITY_ASSESSMENT:7 | 5/5 | 0.952 | 0.641 | 0.67 | 721 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(c) The original reads memory it did not set, so the port is compared with a run of the original in which that memory is 0.

The C++ times include copying an image and drawing the score as text.

# SSIM

`dip_algo.metrics.ssim` · [All algorithms](../../README.en.md#algorithms)

Structural similarity of two gray images, at one scale or combined over five scales.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `assess_quality_using_ssim` | Structural similarity. | IMAGE_QUALITY_ASSESSMENT:8 |
| `assess_quality_using_multi_scale_ssim` | Multi-scale structural similarity. | IMAGE_QUALITY_ASSESSMENT:9 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.metrics.ssim.<function>)`).

## Example

```python
import cv2
from dip_algo.metrics.ssim import assess_quality_using_multi_scale_ssim, assess_quality_using_ssim

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
print(assess_quality_using_ssim(ref, tar), assess_quality_using_multi_scale_ssim(ref, tar))
```

## Parameters

### `SsimConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `ALPHA` | float | `0.5` | Luminance exponent (code comment). |
| `BETA` | float | `1.34` | Contrast exponent (code comment). |
| `GAMMA` | float | `0.5` | Structure exponent (code comment). |
| `L` | int | `255` | Dynamic range, 2^8 - 1 (code comment). |
| `K1` | float | `0.01` | Stabilization constant 1 (code comment). |
| `K2` | float | `0.03` | Stabilization constant 2 (code comment). |
| `F` | int | `0` | Down-sampling factor; 0 chooses `max(1, round(min(W, H) / 256))`, 1 = no down-sampling (code comment; other values from code). |
| `GAUSSIAN` | one of [0, 1] | `1` | 1 = 11x11 Gaussian window, 0 = 8x8 square window (code comment). |

### `MultiScaleSsimConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `WANG` | one of [0, 1] | `0` | 1 = original algorithm by Wang et al., 0 = MS-SSIM* by Rouse/Hemami (header comment). |
| `GAUSSIAN` | one of [0, 1] | `1` | 1 = 11x11 Gaussian window, 0 = 8x8 square window (header comment). |
| `SCALES` | int | `5` | Number of scaled images (header comment). |
| `ALPHAS` | tuple[float, ...] | `(0.0, 0.0, 0.0, 0.0, 0.1333)` | Luminance exponent of each scale, `SCALES` values (header comment). |
| `BETAS` | tuple[float, ...] | `(0.0448, 0.2856, 0.3001, 0.2363, 0.1333)` | Contrast exponent of each scale, `SCALES` values (header comment). |
| `GAMMAS` | tuple[float, ...] | `(0.0448, 0.2856, 0.3001, 0.2363, 0.1333)` | Structure exponent of each scale, `SCALES` values (header comment). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* SSIM of an image smaller than the window in either direction is the empty sum divided by the
  (possibly negative) number of window positions: 0, or NaN when that number is 0.
* Multi-scale SSIM returns infinity when the image is too small (with the default five scales
  and 11x11 window: smaller than 176 pixels in either direction).
* The structure term (`CalculateStructure`) receives the two variances where its parameters
  are standard deviations. It only tests them for zero, so this does not change the result.

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package; pass the already reduced images.

## Implementation

Numba loops in the original's precision (float32 images, float32 products added to a
double sum in kernel order, no fastmath). The convolution adds one kernel element for a whole row
of pixels at a time; every pixel still sums its elements in the original order.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_QUALITY_ASSESSMENT:8 | 5/5 | 38.181 | 12.360 | 0.32 | 1546 |
| IMAGE_QUALITY_ASSESSMENT:9 | 5/5 | 52.219 | 16.343 | 0.31 | 1747 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

The C++ times include copying an image and drawing the score as text.

## References

Cited in the comments of the original program:

* `assess_quality_using_ssim`: Image Quality Assessment: From Error Visibility to Structural Similarity, 2004
* `assess_quality_using_ssim`: Image Quality Assessment: From Error Visibility to Structural Similarity, ITIP 2004
* `assess_quality_using_multi_scale_ssim`: Analyzing the Role of Visual Structure in the Recognition of Natural Image Content with Multi-Scale SSIM, SPIE Human Vision and Electronic Imaging XIII, San Jose, CA 2008

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

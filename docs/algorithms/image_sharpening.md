# Image sharpening

`dip_algo.filtering.image_sharpening` · [All algorithms](../../README.en.md#algorithms)

Sharpens a gray image with fixed 3x3 masks, or by adding or subtracting a blurred copy.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `make_sharpening_image` | Sharpen with one of six 3x3 kernels. | IMAGE_SHARPENING:1 |
| `run_high_boost_filtering` | 3x3 high-boost filtering. | IMAGE_SHARPENING:2 |
| `make_subtraction_image` | `MakeSubtractionImage`: `image1 - image2` clamped to [0, 255]. | - |
| `run_unsharpening_filtering` | Unsharp filtering: original minus n x n box blur. | IMAGE_SHARPENING:3 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.image_sharpening.<function>)`).

## Example

```python
import cv2
from dip_algo.filtering.image_sharpening import make_sharpening_image

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", make_sharpening_image(image, method=0))
```

## Parameters

### `ImageSharpeningConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `ALPHA_VAL` | float | `1.5` | High-boost factor: 1 = high-pass filtering, above 1 = high-boost filtering; edges get sharper as the value grows (header comment). |
| `ENHANCE_RESULT` | one of [0, 1] | `1` | 1 = add 128 to the high-boost and unsharp results to make them easier to see (header comment), saturated at 255 (from code). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `make_sharpening_image` | `method` | one of [0, 1, 2, 3, 4, 5] | `0` | Kernel index 0..5 (0: 1/-2/5 kernel, 1: 4-neighbor Laplacian + 5, 2: 8-neighbor + 9, 3: contrast kernel with -7 center, 4 and 5: softened 4-neighbor kernels divided by 6 and 4). |
| `run_unsharpening_filtering` | `method` | one of [0, 1, 2] | `0` | Blur mask size selector, 0 = 3x3, 1 = 5x5, 2 = 7x7. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

`RunConvolutionForSharpen` is the same code as `RunConvolutionForBlur` and is
shared with `filtering.image_blurring` (Numba, float64). Original quirks reproduced
on purpose:

* The convolution output is shifted up-left and its last row/column of windows is
  skipped; unwritten pixels stay 0 (see `filtering.image_blurring`).
* High-boost: the weight `(9 * alpha - 1) / 9` is written to `mask[8]` (bottom-right
  corner) instead of the center `mask[4]`, so the mask is `-alpha/9` everywhere
  except the bottom-right entry.
* With `ENHANCE_RESULT` every pixel, including the unwritten zero border, gets +128
  with saturation at 255. For the unsharp filter the subtraction is clamped at 0 first,
  so the result is always in [128, 255].
* Unsharp: the pixels the blur did not write are 0 in the zero-initialized temporary
  buffer, so there the "difference" is the original pixel itself.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_SHARPENING:1 | 5/5 | 2.449 | 1.793 | 0.73 | 228 |
| IMAGE_SHARPENING:2 | 5/5 | 3.234 | 2.014 | 0.62 | 232 |
| IMAGE_SHARPENING:3 | 5/5 | 2.710 | 2.159 | 0.80 | 227 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

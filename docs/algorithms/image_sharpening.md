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
| `make_sharpening_image` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |
| `run_high_boost_filtering` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |
| `run_unsharpening_filtering` | `method` | one of [0, 1, 2] | `0` | Blur mask size selector, 0 = 3x3, 1 = 5x5, 2 = 7x7. |
| `run_unsharpening_filtering` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |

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

## Original vs fixed

These functions keep the behavior of the original by default. `compat="fixed"` gives the corrected behavior. The corrections are checked by hand-computed small inputs and by an independent evaluation of the same definition (tests/fixed).

| Function | `compat="original"` (default) | `compat="fixed"` |
|---|---|---|
| `make_sharpening_image` | Shifts the output up-left by one pixel and skips the last row and column of windows (see `filtering.image_blurring.run_convolution_for_blur`). | Stores the result at the window center and computes every window that fits. |
| `run_high_boost_filtering` | Puts the weight `(9 * alpha - 1) / 9` at the bottom-right of the mask (all other weights `-alpha / 9`), shifts the output up-left by one pixel, skips the last row and column of windows and adds 128 to every pixel, also to the border it did not compute. | Uses the high-boost mask `A * f - (3x3 mean of f)`: `(9 * alpha - 1) / 9` at the center and `-1 / 9` elsewhere. It stores the result at the window center, computes every window that fits and adds 128 only where it computed; the one-pixel border stays 0. The other weights differ from the original only when `alpha != 1`. |
| `run_unsharpening_filtering` | Subtracts the box blur of `"original"` (shifted up-left, see `filtering.image_blurring.make_blurring_image`); where the blur was not computed it subtracts 0, and it adds 128 to every pixel. | Subtracts the centered blur of `compat="fixed"` and adds 128 only where the blur was computed; the border where the n x n window does not fit is 0 in both outputs. |

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_SHARPENING:1 | 5/5 | 2.449 | 1.793 | 0.73 | 228 |
| IMAGE_SHARPENING:2 | 5/5 | 3.234 | 2.014 | 0.62 | 232 |
| IMAGE_SHARPENING:3 | 5/5 | 2.710 | 2.159 | 0.80 | 227 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

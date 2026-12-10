# Image blurring

`dip_algo.filtering.image_blurring` · [All algorithms](../../README.en.md#algorithms)

Blurs a gray image by convolution with fixed masks.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_convolution_for_blur` | Convolve a gray image with a float64 mask the way `RunConvolutionForBlur` does. | - |
| `make_blurring_image` | Box-mean blur. | IMAGE_BLURRING:1 |
| `run_uniform_filtering` | 5x5 "uniform" mask blur. | IMAGE_BLURRING:2 |
| `run_bartlett_filtering` | Bartlett (triangle) mask blur. | IMAGE_BLURRING:3 |
| `run_fast_3by3_blurring` | Fast integer 3x3 blur (`RunFast3by3Blurring` -> `RunBlurring`). | IMAGE_BLURRING:4 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.image_blurring.<function>)`).

### Function notes

**`run_convolution_for_blur`**: For every window with top-left corner `(i, j)`, `0 <= i < H - maskHeight` and
`0 <= j < W - maskWidth`, the sum of `pixel * weight` (float64, row-major
order) is rounded with `(int)(var + 0.5)`, clamped to [0, 255] and stored at
`(i, j)`. All other pixels are 0.

**`run_fast_3by3_blurring`**: Each interior pixel becomes the sum of its 8 neighbors divided by 8 (`>> 3`); the
center pixel is excluded. The one-pixel border is 0.

## Example

```python
import cv2
from dip_algo.filtering.image_blurring import make_blurring_image

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", make_blurring_image(image, method=2))  # 7x7 mean
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_convolution_for_blur` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |
| `make_blurring_image` | `method` | one of [0, 1, 2] | `0` | `MASK_SIZE_3` (0), `MASK_SIZE_5` (1) or `MASK_SIZE_7` (2). |
| `make_blurring_image` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |
| `run_uniform_filtering` | `method` | one of [0, 1, 2, 3] | `0` | 0 rectangular, 1 circular (radius 2.5), 2 triangular, 3 pyramidal. |
| `run_uniform_filtering` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |
| `run_bartlett_filtering` | `method` | one of [0, 1] | `0` | `MASK_SIZE_3` (0, 1-2-1 mask) or `MASK_SIZE_5` (1, 1-2-3-2-1 mask). |
| `run_bartlett_filtering` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |

## Details

The first three share `run_convolution_for_blur` (Numba loop, C `double`
arithmetic and summation order kept in float64). The original quirks are reproduced on
purpose:

* The convolution result of the window whose top-left corner is `(i, j)` is stored at
  `(i, j)` (not at the window center), i.e. the output is shifted up-left by half the
  mask size, and only `i < height - maskHeight`, `j < width - maskWidth` are written
  (the last valid row/column of windows is skipped). Pixels not written keep the
  zero-initialized buffer content, so they are 0 here.
* The pyramidal mask is not symmetric (its last row is `0 0 1 2 0`) and its weights
  sum to 27 while it is divided by 25.
* The fast 3x3 blur writes `(sum of the 3x3 window - center) >> 3` to the interior
  only; the one-pixel border stays 0.

## Original vs fixed

These functions keep the behavior of the original by default. `compat="fixed"` gives the corrected behavior. The corrections are checked by hand-computed small inputs and by an independent evaluation of the same definition (tests/fixed).

| Function | `compat="original"` (default) | `compat="fixed"` |
|---|---|---|
| `run_convolution_for_blur` | Stores the result of the window with top-left corner `(i, j)` at `(i, j)`, so the output is shifted up-left by half the mask size, and skips the last row and column of windows. | Stores it at the window center `(i + maskHeight // 2, j + maskWidth // 2)` and computes every window that fits in the image. The border where the window does not fit stays 0 in both. |
| `make_blurring_image` | Shifts the output up-left by half the mask size and skips the last row and column of windows (see `run_convolution_for_blur`). | Stores the result at the window center and computes every window that fits. |
| `run_uniform_filtering` | Shifts the output up-left by half the mask size and skips the last row and column of windows (see `run_convolution_for_blur`). The pyramidal mask (method 3) has the last row `0 0 1 2 0` (not symmetric) and weights that sum to 27, divided by 25. | Stores the result at the window center and computes every window that fits; its pyramidal mask has the last row `0 0 1 0 0` (symmetric, weights sum to 25). |
| `run_bartlett_filtering` | Shifts the output up-left by half the mask size and skips the last row and column of windows (see `run_convolution_for_blur`). | Stores the result at the window center and computes every window that fits. |

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_BLURRING:1 | 5/5 | 2.334 | 1.824 | 0.78 | 268 |
| IMAGE_BLURRING:2 | 5/5 | 5.977 | 5.306 | 0.89 | 290 |
| IMAGE_BLURRING:3 | 5/5 | 2.319 | 1.786 | 0.77 | 276 |
| IMAGE_BLURRING:4 | 5/5 | 0.330 | 0.053 | 0.16 | 217 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

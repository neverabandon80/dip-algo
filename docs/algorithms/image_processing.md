# Basic image processing

`dip_algo.basic.image_processing` · [All algorithms](../../README.en.md#algorithms)

Small utilities on gray images that other programs need first.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `make_half_size_image_using_mean` | Halve both dimensions by averaging each 2x2 block (integer mean, floor). | - |
| `extract_roi_image` | Copy the rectangle with upper-left corner (x, y) and the given size. | ROI_EXTRACTION:1 |
| `separate_left_and_right_region` | Split into the left half and the horizontally mirrored right half. | ROI_EXTRACTION:2 |
| `resize_image_using_nearest_neighbor` | Nearest-neighbor resize with `x = W*i // width` (integer arithmetic). | IMAGE_INTERPOLATION:1 |
| `resize_image_using_bilinear_cv` | Fixed-point bilinear resize modeled on OpenCV's `INTER_LINEAR` (11-bit weights). | IMAGE_INTERPOLATION:2 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.basic.image_processing.<function>)`).

### Function notes

**`make_half_size_image_using_mean`**: For odd sizes the last row/column is ignored (output is (H//2, W//2)).

**`resize_image_using_bilinear_cv`**: By default it reproduces the original, including its row-cache behavior and the reads
outside a source row when enlarging; `compat="fixed"` corrects both (see Compat).

The original's static tables limit it to input and output widths up to 720 and output
heights up to 480; the port has no such limit.

## Example

```python
import cv2
from dip_algo.basic.image_processing import extract_roi_image, make_half_size_image_using_mean, resize_image_using_bilinear_cv

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
roi = extract_roi_image(image, x=10, y=20, width=200, height=100)
half = make_half_size_image_using_mean(image)
resized = resize_image_using_bilinear_cv(image, 360, 240)
print(roi.shape, half.shape, resized.shape)
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `extract_roi_image` | `x` | int | required | Left column of the rectangle. |
| `extract_roi_image` | `y` | int | required | Top row of the rectangle. |
| `extract_roi_image` | `width` | int | required | Width of the rectangle in pixels. |
| `extract_roi_image` | `height` | int | required | Height of the rectangle in pixels. |
| `resize_image_using_nearest_neighbor` | `width` | int | required | Width of the output in pixels. |
| `resize_image_using_nearest_neighbor` | `height` | int | required | Height of the output in pixels. |
| `resize_image_using_bilinear_cv` | `width` | int | required | Width of the output in pixels. |
| `resize_image_using_bilinear_cv` | `height` | int | required | Height of the output in pixels. |
| `resize_image_using_bilinear_cv` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |

## Details

Half-size reduction, ROI extraction, left/right split and two resize methods of the
original code. Inputs are uint8 gray images of shape (H, W).

`ROISelector` (interactive mouse ROI selection, driver case ROI_EXTRACTION:3) is not
ported: it is a GUI loop, not an algorithm.

## Original vs fixed

These functions keep the behavior of the original by default. `compat="fixed"` gives the corrected behavior. The corrections are checked by hand-computed small inputs and by an independent evaluation of the same definition (tests/fixed).

| Function | `compat="original"` (default) | `compat="fixed"` |
|---|---|---|
| `resize_image_using_bilinear_cv` | Reproduces the original. When two consecutive output rows share a source row, it reloads only `width` samples of the next source row: when shrinking, columns from `width` on are interpolated with a stale row; when enlarging, the copy runs on into the following image rows (past the end of the image it reads 0 here; the original reads outside its buffer). When enlarging, the first output columns read the sample left of the row buffer (`row[-1]`; here the last entry of the row buffer). | Reloads the whole source row and, as OpenCV does, uses source column 0 with weight 1 where the sample position is left of column 0. The arithmetic is otherwise the original's (11-bit weights, the same rounding). |

## Notes

* **Change in 0.2.** `resize_image_using_bilinear_cv` (default `compat="original"`): when enlarging, values that 0.1 read from outside the input buffer are now defined as 0. All other default results are unchanged.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_INTERPOLATION:1 | 5/5 | 7.913 | 3.521 | 0.45 | 4 |
| IMAGE_INTERPOLATION:2 | 5/5 | 0.241 | 0.288 | 1.20 | 1051 |
| ROI_EXTRACTION:1 | 5/5 | 0.038 | 0.005 | 0.12 | 0 |
| ROI_EXTRACTION:2 | 5/5 | 0.267 | 0.063 | 0.23 | 0 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

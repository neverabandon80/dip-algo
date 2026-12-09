# MSER

`dip_algo.edges_features.maximally_stable_extremal_regions` · [All algorithms](../../README.en.md#algorithms)

Finds regions whose area hardly changes over a range of thresholds, for dark and for bright regions, with the linear-time algorithm, and draws an ellipse for each region.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `msers` | Extract maximally stable extremal regions of an 8-bit gray image (`MSERs` object constructed with these arguments, then `operator`). | - |
| `draw_ellipse` | Draw the ellipse of every region (`DrawEllipse` with `depth = 1`). | - |
| `extract_maximally_stable_extremal_regions` | Extract dark (8-connected) and bright (4-connected) MSERs and draw their ellipses. | MSER_PROCESSING:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.maximally_stable_extremal_regions.<function>)`).

### Function notes

**`msers`**: Dark regions (minima of the component tree) are found; run on the inverted image for
bright regions. Defaults are the `MSERs` constructor defaults.

**`draw_ellipse`**: The ellipse is centered on the region centroid with axes of twice the standard
deviations (eigenvectors of the moment covariance), sampled at `t = 0, 0.001, ...
< 2 * PI_FOR_MSER`.

## Example

```python
import cv2
from dip_algo.edges_features.maximally_stable_extremal_regions import extract_maximally_stable_extremal_regions

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
result = extract_maximally_stable_extremal_regions(image, image)
print(len(result.regions8), "dark and", len(result.regions4), "bright regions")
cv2.imwrite("result.png", result.result_image)
```

## Parameters

### `MaximallyStableExtremalRegionsConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `DELTA` | int | `2` | DELTA parameter of the MSERs algorithm; roughly, the stability of a region is the relative variation of the region area when the intensity is changed by delta (header comment, `MSERs.h`). Must be > 0 (the original asserts). |
| `MIN_AREA` | float | `0.0005` | Minimum area of any stable region relative to the image domain area (header comment, `MSERs.h`). Converted to pixels as `(int)(MIN_AREA * W * H)` (from code). Must be >= 0 and < `MAX_AREA`. |
| `MAX_AREA` | float | `0.1` | Maximum area of any stable region relative to the image domain area (header comment, `MSERs.h`). Converted as `(int)(MAX_AREA * W * H)` (from code). Must be <= 1. |
| `MAX_VARIATION` | float | `0.5` | Maximum variation (absolute stability score) of the regions (header comment, `MSERs.h`). Must be > 0. |
| `MIN_DIVERSITY` | float | `0.5` | Minimum diversity of the regions; when the relative area of two nested regions is below this threshold, only the most stable one is selected (header comment, `MSERs.h`). Must be in [0, 1). |
| `PI_FOR_MSER` | float | `3.141592653589793` | Math constant pi (from code: `DrawEllipse` runs `t` from 0 to `2 * PI_FOR_MSER` in steps of 0.001). Not a CLI option. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `msers` | `delta` | int | `2` | Intensity step over which the region area variation is measured (> 0). |
| `msers` | `min_area` | float | `0.0001` | Minimum region area relative to H * W (>= 0, < max_area). |
| `msers` | `max_area` | float | `0.5` | Maximum region area relative to H * W (<= 1). |
| `msers` | `max_variation` | float | `0.5` | Maximum variation of a region (> 0). |
| `msers` | `min_diversity` | float | `0.33` | Minimum relative area difference between nested regions, in [0, 1). |
| `msers` | `eight` | bool | `False` | Use 8-connected pixels instead of 4-connected. |
| `draw_ellipse` | `color` | int | required | Gray value of the ellipse points (`color[0]`). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Input limits (undefined behavior in the original -> `ValueError`): `pixel << 4` is a
signed `int` (needs `H * W <= 2**27`) and `accumulate` computes `x * x`/`y * y`
in `int` (needs `W, H <= 46341`). The original has no fixed-size buffers.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* `DrawEllipse` converts `x + (...) * 2.0 + 0.5` with `(int)` (truncation toward
  zero), so points in `(-1, 0)` land on column/row 0. A NaN or out-of-`int`-range
  coordinate (cvttsd2si gives `INT_MIN`) fails the bounds test and is skipped.
* `if (b)` takes the eigenvector branch for NaN `b`.
* `MSERs::operator()` evaluates `boundaryPixels[priority].empty()` before
  `priority < 256` and so reads `boundaryPixels[256]`, one past the array (undefined
  behavior, read only; the loop ends either way). This port checks `priority < 256`
  first; the result is the same.

## Differences and limits

* `ExtractMaximallyStableExtremalRegions` inverts its input `grayImage` in place, so
  the caller's image is left inverted. This port does not modify its input (outputs are
  returned, never written into arguments); the inverted image is only used internally.
  The returned outputs are the same as the original's.

## Implementation

The component-tree construction (`MSERs::operator()`/`processStack`) and
the stability analysis (`Region::process`/`save`/`check`) are one Numba kernel.
The C++ pointer pool (`pool_`, `doublePool`) becomes parallel arrays indexed by the
pool position (parent/child/next indices, `-1` = null), allocated once at the upper
bound `2 * H * W + 2` (untouched pages are not committed); the 256 `boundaryPixels`
vectors become 256 LIFO linked lists in one node array.
The recursive `process`/`save`/`check` are iterative pre-order walks that visit
the nodes in the original order (children in `child_`/`next_` list order, i.e. the
most recently merged child first). Moments are C `double` accumulated in the original
order. `DrawEllipse` is a Numba loop; its `cos(t)`/`sin(t)` values are computed once
with Python `math.cos`/`math.sin` (glibc libm, as called by the original) for the exact
`t` sequence of the C loop. No OpenCV call is involved.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| MSER_PROCESSING:1 | 5/5 | 56.853 | 41.137 | 0.72 | 1873 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `extract_maximally_stable_extremal_regions`: paper: "Linear Time Maximally Stable Extremal Regions", ECCV 2008.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

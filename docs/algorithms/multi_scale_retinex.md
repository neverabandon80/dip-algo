# Multi-scale retinex

`dip_algo.enhancement.multi_scale_retinex` · [All algorithms](../../README.en.md#algorithms)

Subtracts the logarithm of Gaussian-blurred copies at several scales from the logarithm of the image, weights the result with a color restoration term and stretches it to 8 bits.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_multi_scale_retinex` | Multi-scale retinex with color restoration. | IMAGE_ENHANCEMENT:6 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.multi_scale_retinex.<function>)`).

## Example

```python
import cv2
from dip_algo.enhancement.multi_scale_retinex import run_multi_scale_retinex

image = cv2.imread("input.png")  # BGR
cv2.imwrite("result.png", run_multi_scale_retinex(image))
```

## Parameters

### `MultiScaleRetinexConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `SCALE` | int | `240` | Largest Gaussian scale (header comment: "Scale"). |
| `NSCALES` | int | `3` | Number of scales, 1..8 (header comment: "Scales"; from code: size of the scale array). |
| `SCALES_MODE` | one of [0, 1, 2] | `0` | Distribution of the scales with three or more of them (from code: 0 uniform, 1 low, 2 high). |
| `CVAR` | float | `1.2` | Output range in standard deviations around the mean (header comment: "A variant"). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* The input of each scale is the row-filtered image of the previous scale (the original
  overwrites its channel buffer), so the scales are not independent.
* The backward pass of the recursive filter reads the forward pass without its 3-sample
  offset, so the result is shifted by three pixels.

## Differences and limits

The original's fixed buffers hold 720 * 480 pixels, so larger images overflow
them; this port has no size limit.

## Implementation

Numba kernels in the original's precision (recursive Gaussian coefficients in
`double`, everything else in `float`, same operation order, no fastmath). Columns are
filtered for all columns of a row at a time instead of column by column (every column is
independent, so all values are identical), and `log(pixel + 1)` is tabulated.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_ENHANCEMENT:6 | 4/4 | 136.830 | 79.557 | 0.58 | 1323 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `run_multi_scale_retinex`: D. J. Jobson, Z. Rahman, and G. A. Woodell. A multi-scale Retinex for bridging the gap between color images and the human observation of scenes. IEEE Transactions on Image Processing, 1997, 6(7): 965-976

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

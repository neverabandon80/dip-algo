# Edge-preserving smoothing

`dip_algo.filtering.edge_preserving_smoothing` · [All algorithms](../../README.en.md#algorithms)

Kuwahara and Nagao-Matsuyama output the mean of the sub-window with the smallest variance; the bilateral filter weights neighbors by distance and by gray-level difference.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_kuwahara_filtering` | Kuwahara filter (`RunKuwaharaFiltering`, Kuwahara et al. 1976). | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:2 |
| `run_kuwahara_filtering_based_on_various_mask` | Kuwahara filter on a square mask. | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:4 |
| `run_nagao_matsuyama_filtering` | Nagao-Matsuyama filter on a 5x5 mask. | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:5 |
| `run_bilateral_filtering` | Brute-force bilateral filter (`RunBilateralFiltering`, Tomasi & Manduchi 1998). | EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:6 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.edge_preserving_smoothing.<function>)`).

### Function notes

**`run_kuwahara_filtering`**: For every pixel at least `2k` from the border (`k = KUWAHARA_K_VAL`), the four
`(2k + 1) x (2k + 1)` sub-windows sharing the pixel as a corner are compared by
`n * sum(g^2) - sum(g)^2` (C `int`); the output is the integer mean of the first
sub-window (order top-left, top-right, bottom-left, bottom-right) with the smallest
value. Other pixels are 0.

**`run_kuwahara_filtering_based_on_various_mask`**: The mask of size `M = 3, 5, 7` (`method` 0, 1, 2) is split into four overlapping
`(M + 1) / 2` square regions (top-left, bottom-left, top-right, bottom-right); the
output is the mean (C `double`) of the first region with the minimum variance,
rounded by `+ 0.5` and truncation. The mask's top-left corner is the output pixel:
positions `i < H - M`, `j < W - M` are written, the rest is 0.

**`run_nagao_matsuyama_filtering`**: Nine regions of the 5x5 mask (a 9-pixel region and eight 7-pixel regions, built as in
the original, see the module docstring) get a mean and variance in C `double`; the
output is the mean of the selected region rounded by `+ 0.5` and truncation. The
mask's top-left corner is the output pixel: positions `i < H - 5`, `j < W - 5` are
written, the rest is 0.

**`run_bilateral_filtering`**: Weights `exp(-d^2 / (2 sigma_d^2)) * exp(-g^2 / (2 sigma_r^2))` over the
`(2 s + 1)^2` window, `s = ceil(BILATERAL_SIGMA_RULE * BILATERAL_SIGMA_DOMAIN)`;
gray differences are clamped to `ceil(BILATERAL_SIGMA_RULE * BILATERAL_SIGMA_RANGE)`.
Sums in C `double` in the original order; the result is truncated. Pixels closer
than `s` to the border are 0.

## Example

```python
import cv2
from dip_algo.filtering.edge_preserving_smoothing import run_kuwahara_filtering

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", run_kuwahara_filtering(image))
```

## Parameters

### `EdgePreservingSmoothingConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `KUWAHARA_K_VAL` | int | `1` | Kuwahara parameter `k` (header comment: must be positive; the window size is `w = 4 * k + 1`). Each of the four sub-windows is `(2k + 1) x (2k + 1)` (from code). Must be >= 0. |
| `BILATERAL_SIGMA_RANGE` | float | `30.0` | Range (gray difference) sigma of the bilateral filter (from code; header comment: parameter of RunBilateralFiltering). Must be > 0. |
| `BILATERAL_SIGMA_DOMAIN` | float | `3.0` | Spatial sigma of the bilateral filter (header comment: strongly affects the run time). Must be > 0. |
| `BILATERAL_SIGMA_RULE` | float | `3.0` | Multiplier of both bilateral sigmas giving the half window sizes `ceil(BILATERAL_SIGMA_RULE * sigma)` (function-local constant, from code: "3-sigma rule"). The spatial half window is the filter radius; gray differences above the range half window get the weight of the half window. Must be > 0. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_kuwahara_filtering_based_on_various_mask` | `method` | one of [0, 1, 2] | `0` | 0 (3x3, the driver value), 1 (5x5) or 2 (7x7). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Output pixels the original never writes keep the zero-initialized destination buffer
(0 here): the border of width `2 * k` (Kuwahara), the last `mask` rows/columns
(various-mask Kuwahara: positions `i < H - mask`, `j < W - mask`; the result is
anchored at the top-left of the mask, i.e. shifted by `mask // 2` pixels), the last 5
rows/columns (Nagao-Matsuyama, same anchoring) and the border of width
`ceil(3 * sigma_domain)` (bilateral).

Invalid parameters for which the original divides by zero, reads uninitialized memory or
converts NaN to an integer raise `ValueError` (see each function).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* `RunSubNagaoMatsuyama`: region 1 takes `mask[0][0..3]`, `mask[1][0..3]`,
  `mask[2][0]` (the `break` at `ct == 9` only leaves the inner loop of a 4x4 scan),
  region 2 contains `mask[2][2]` twice, and the minimum variance is
  `min(var[7], var[8])` (the loop `minVar = min(var[i], var[i+1])` overwrites
  `minVar`); the output is the mean of the first region whose variance equals it.
* `RunKuwaharaFiltering`: the variance terms `count * sum_sq - sum * sum` are C
  `int` and wrap around for large `KUWAHARA_K_VAL` (possible from `k = 10`, a
  21x21 sub-window); the wrapped 32-bit values are compared as in the original (`int`
  overflow is undefined behavior in C; the reference build uses `-fwrapv`, and MSVC
  wraps as well). Only the default `k = 1` is verified against the original binary.

## Differences and limits

* Settings other than the defaults (a Kuwahara `k` of 10 or more, and bilateral parameters) were compared with literal transcriptions in the tests, not with the original program.

## Implementation

Every per-pixel loop is a Numba kernel mirroring the C loop and operation
order (no fastmath). Kernels that divide use `error_model="numpy"` (IEEE division
without Numba's zero-divisor check, as in C). The bilateral weight tables use Python
`math.exp` (the same libm `exp` as the original). `pow(x, 2.0)` of the original is
written `x * x` (GCC folds `pow(x, 2.0)` to `x * x`; both are the correctly rounded square). No OpenCV call
exists in the original, so no cv2 is used.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:2 | 5/5 | 8.978 | 12.127 | 1.35 | 603 |
| EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:4 | 5/5 | 71.702 | 16.905 | 0.24 | 563 |
| EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:5 | 5/5 | 45.591 | 34.457 | 0.76 | 561 |
| EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:6 | 5/5 | 145.302 | 127.732 | 0.88 | 514 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `run_kuwahara_filtering`: Kuwahara et al. (1976) "Digital Processing of Biomedical Images"  Plenum Press, pp. 187-203
* `run_bilateral_filtering`: Tomasi C. and Manduchi R. (1998) "Bilateral Filtering for Gray and Colored Images". Proc. of the IEEE Int. Conf. on Computer Vision, pp. 836-846

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

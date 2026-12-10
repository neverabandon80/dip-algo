# Color constancy

`dip_algo.color.color_constancy` · [All algorithms](../../README.en.md#algorithms)

Each method estimates one gain per color channel from the whole image and multiplies every pixel by it. Gray World uses the channel means, Shades of Gray a Minkowski norm with p = 6, and Max RGB the channel maxima.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `process_for_gw` | Channel gains of the Gray World / Shades of Gray family. | - |
| `process_max_rgb` | Channel gains of Max RGB. | - |
| `run_gray_world` | Gray World color constancy (`RunGrayWorld`, p=1, m=2). | COLOR_CONSTANCY:1 |
| `run_shades_of_gray` | Shades of Gray color constancy (`RunShadesOfGray`, p=6, m=2). | COLOR_CONSTANCY:2 |
| `run_max_rgb` | Max RGB (white patch) color constancy (`RunMaxRGB`, p=6 unused, m=0). | COLOR_CONSTANCY:3 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.color.color_constancy.<function>)`).

### Function notes

**`process_for_gw`**: Computes the Minkowski p-norm mean `(sum(v**p) / N) ** (1/p)` of each channel in
float32 and turns the three means into gains with normalization `m`:
0 = mean of the three / channel, 1 = max of the three / channel,
2 = (normalize the vector to unit length, then) max / channel.

**`process_max_rgb`**: Takes the maximum of each channel and returns `max_of_three / channel_max`
(computed in double, stored as float32). With `m == 1` the maxima are first
normalized to a unit vector. `p` is unused, as in the original.

## Example

```python
import cv2
from dip_algo.color.color_constancy import run_gray_world, run_max_rgb, run_shades_of_gray

image = cv2.imread("input.png")  # BGR
cv2.imwrite("gray_world.png", run_gray_world(image))
cv2.imwrite("shades_of_gray.png", run_shades_of_gray(image))
cv2.imwrite("max_rgb.png", run_max_rgb(image))
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `process_for_gw` | `p` | int | required | Minkowski norm order (> 0). |
| `process_for_gw` | `m` | int | required | Normalization mode (0, 1 or 2; other values leave the raw means). |
| `process_max_rgb` | `p` | int | required | Unused (kept for the original signature). |
| `process_max_rgb` | `m` | int | required | 1 = normalize before taking ratios, anything else = plain ratios. |
| `run_shades_of_gray` | `p` | int | `6` | Minkowski norm order, above 0 (constant in the function, from code). |

## Details

The original only displays its result (`cvShowImage`) and assigns it to a local
pointer, so the caller's `resultImage` buffer is never written.
This port RETURNS the computed image instead; it equals what the original displays.

## Implementation

Precision follows the original: the Minkowski sums are accumulated sequentially in
`float` (float32) in row-major order, `pow` is the float overload (`powf`; Numba's
float32 `**` calls the same libm function), the gains are float32, and the result is
`(unsigned char)min(v * gain, 255)` (truncation, no rounding). Numba loops are used for
the accumulation and the per-pixel scaling. `ColorConstancyConfig.h` defines no
parameters, so there is no Config dataclass; `p` and `m` are fixed per method as in
the original.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| COLOR_CONSTANCY:1 | 4/4 | 8.026 | 7.169 | 0.89 | 405 |
| COLOR_CONSTANCY:2 | 4/4 | 8.130 | 7.129 | 0.88 | 417 |
| COLOR_CONSTANCY:3 | 4/4 | 1.986 | 0.962 | 0.48 | 399 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* "Is Machine Colour Constancy Good Enough?", ECCV 1998
* `run_gray_world`: Is Machine Colour Constancy Good Enough?, ECCV 1998.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

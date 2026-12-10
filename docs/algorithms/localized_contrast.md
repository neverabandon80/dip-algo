# Localized contrast enhancement

`dip_algo.enhancement.localized_contrast` · [All algorithms](../../README.en.md#algorithms)

Propagates local minimum and maximum maps over the image and stretches every pixel within its local range.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_contrast_enhancement_using_localized_contrast_manipulation` | Local contrast enhancement with propagated minimum/maximum maps. | IMAGE_ENHANCEMENT:2 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.localized_contrast.<function>)`).

## Example

```python
import cv2
from dip_algo.enhancement.localized_contrast import run_contrast_enhancement_using_localized_contrast_manipulation

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", run_contrast_enhancement_using_localized_contrast_manipulation(image))
```

## Parameters

### `LocalizedContrastConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `CONDUCTIVITY_FACTOR` | float | `0.1` | Fraction of the result range clipped at each end (header comment: conductivity, range [0, 1]; from code). |
| `RESISTANCE_FACTOR` | float | `0.95` | Weight of the propagated neighbor in the local minimum/maximum maps (header comment: resistance of the anisotropic propagation; from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

The local average map is never initialized from the
image (the original assigns another map twice), so the local average is always 0; pixels whose
local minimum and maximum coincide divide by zero and become 0.

## Differences and limits

The original's fixed buffers hold 720 * 480 pixels, so larger images overflow
them; this port has no size limit.

## Implementation

Numba loops, C `float` arithmetic in the original order (no fastmath, IEEE
division).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_ENHANCEMENT:2 | 5/5 | 17.016 | 10.508 | 0.62 | 1213 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `run_contrast_enhancement_using_localized_contrast_manipulation`: Yu Z. and Bajaj C. (2004) "A Fast and Adaptive Algorithm for Image Contrast Enhancement" Proc. of the IEEE ICIP'04, pp. 1001-1004

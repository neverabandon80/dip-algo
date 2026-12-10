# CLAHE

`dip_algo.enhancement.clahe` · [All algorithms](../../README.en.md#algorithms)

The image is divided into tiles. Every tile gets its own clipped, equalized gray-level mapping, and the mappings of neighboring tiles are interpolated bilinearly.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_clahe` | Contrast limited adaptive histogram equalization. | IMAGE_ENHANCEMENT:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.clahe.<function>)`).

## Example

```python
import cv2
from dip_algo.enhancement.clahe import ClaheConfig, run_clahe

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
result = run_clahe(image, ClaheConfig())
cv2.imwrite("result.png", result)
```

## Parameters

### `ClaheConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `X_DIVS` | int | `2` | Number of tiles per row (from code: 2 to 16, must divide the width). |
| `Y_DIVS` | int | `2` | Number of tiles per column (from code: 2 to 16, must divide the height). |
| `BIN_NUM` | int | `256` | Number of histogram bins (header comment: 128 is faster; from code: 2 to 256). |
| `CLIMP_LIMIT` | float | `1.8` | Normalized clip limit (from code: must not be 1; 0 or less uses a fixed limit of 16384). |
| `MIN_VAL` | int | `0` | Lowest gray level (from code: below `MAX_VAL`). |
| `MAX_VAL` | int | `255` | Highest gray level (from code: at most 255). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

When the tile size is odd, the two half tiles at the
image border drop a pixel. The image pointer is then one pixel short per row of tiles, so the
following rows of tiles are processed from a shifted position and the last pixels keep their
input value.

## Differences and limits

* The original is a 32-bit program. In a 64-bit process it crashes, because a negative index is
  computed in `unsigned int`; the port follows the 32-bit behavior.
* When the tile height is 1 and the tile width is odd (by default: image height 2, half the
  width odd), the original starts one pixel too early and also overwrites the byte before the
  image; the port skips that position.
* The original overwrites its input; the port returns a new image.
* The conditions the original asserts raise `ValueError`, as do pixels outside
  `MIN_VAL`..`MAX_VAL` (the original reads uninitialized table entries).

* The result differs from `cv2.createCLAHE`, which is another implementation. The image width and height must be multiples of the number of tiles in each direction.

## Implementation

Numba loops with the original's integer arithmetic and C `float` scaling (no
fastmath). This is the original's implementation, not `cv2.createCLAHE`.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_ENHANCEMENT:1 | 4/4 | 1.508 | 1.971 | 1.31 | 977 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

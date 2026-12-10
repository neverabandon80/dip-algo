# Corner detection

`dip_algo.edges_features.corner_detection` · [All algorithms](../../README.en.md#algorithms)

A pixel is a corner if 9 neighboring pixels on a circle of 16 pixels are all brighter than the center plus a threshold, or all darker than the center minus the threshold. Every corner gets a score, and corners with a better neighbor are removed.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `fast_9_detect_corner` | FAST-9 corners without non-maximum suppression. | CORNER_DETECTION:2 |
| `fast_9_score` | FAST-9 corner scores: bisection for the largest threshold in `[b, 255]` at which each corner still passes the segment test. | CORNER_DETECTION:2 |
| `run_non_max_suppression` | Non-maximum suppression of FAST corners. | CORNER_DETECTION:2 |
| `fast_9_detect_corner_nms` | FAST-9 corners with non-maximum suppression. | CORNER_DETECTION:2 |
| `oast9_16_detect_corner` | OAST 9-16 corners without non-maximum suppression. | CORNER_DETECTION:3 |
| `oast9_16_score` | OAST 9-16 corner scores (`oast9_16_score` / `oast9_16_cornerScore`, the FAST bisection on the OAST circle). | CORNER_DETECTION:3 |
| `non_maximum_suppression` | Non-maximum suppression of AST corners (`nonMaximumSuppression`, agastDemo). | CORNER_DETECTION:3 |
| `oast9_16_run_nms` | Scores and non-maximum suppression of OAST 9-16 corners. | - |
| `oast9_16_detect_corner_nms` | OAST 9-16 corners with non-maximum suppression (the two calls of the original's driver). | CORNER_DETECTION:3 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.corner_detection.<function>)`).

### Function notes

**`run_non_max_suppression`**: A corner is dropped if one of its 8 neighbours that is also a corner has a score
`>=` its own (left/right first, then the row above, then the row below).

**`non_maximum_suppression`**: Each corner is merged with the corner directly above and the one to its left; every
merged block keeps only its maximum (ties go to the later corner).

## Example

```python
import cv2
from dip_algo.edges_features.corner_detection import CornerDetectionConfig, fast_9_detect_corner_nms

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
corners = fast_9_detect_corner_nms(image, CornerDetectionConfig(FAST_9_THRESHOLD=30))
print(len(corners), "corners")  # rows of (x, y)
```

## Parameters

### `CornerDetectionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `FAST_9_THRESHOLD` | int | `20` | Segment test threshold `b` of FAST-9: a circle pixel is brighter if `v > center + b` and darker if `v < center - b`; also the start of the score bisection (from code). Driver-local constant `threshold9` of case 2 (driver comment: "the higher the corner response threshold, the fewer corners are detected; default 20"). Must be in `[0, INT_MAX - 255]`. |
| `AST_THR_16` | int | `40` | Segment test threshold `b` of OAST 9-16, same meaning and range as `FAST_9_THRESHOLD` (header comment: "threshold for accelerated segment test (16-, 12- and 8-pixel mask)"). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Origins of the ported code:

* FAST-9 corner test, score and non-maximum suppression: derived from fast-C-src by
  Edward Rosten (BSD-3-Clause).
* OAST 9-16 corner test, score and non-maximum suppression: derived from the AGAST demo
  (agastDemo) by Elmar Mair, TUM (GPL-3.0-or-later).

Corner lists are `(N, 2)` int32 arrays of `(x, y)` rows in the original order (raster
order for the detectors). Conversion: Numba kernels for every per-pixel loop and both
non-maximum suppressions (literal transcriptions); no cv2 (the original calls no OpenCV).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* FAST/OAST: images smaller than 7x7 yield no corners (empty `(0, 2)` array; the driver
  then fails its `assert(... > 0)`).
* The OAST non-maximum suppression compares only the corner directly above (same `x`) and
  the left neighbour, as in agastDemo; the FAST one compares all 8 neighbours with `>=`.

## Differences and limits

* **Generated decision trees replaced by a compact segment test.** The original
  `FAST_9_Detect_Corner` and `FAST_9_Corner_Score` (fast-C-src, machine-generated
  decision trees) and `OAST9_16_Dectect_Corner` and `oast9_16_cornerScore` (agastDemo,
  machine-generated optimal decision trees) decide "corner at threshold b" with about
  2000-3000 lines of nested comparisons each. Here the same decision is computed as: for
  the 16 circle pixels (in the tree's own index order, which runs around the circle),
  build a "brighter" bit mask (`v > center + b`) and a "darker" bit mask
  (`v < center - b`); the pixel is a corner iff either mask contains 9 circularly
  contiguous set bits (lookup table of 65536 entries), with a necessary-condition
  pre-check on the 4 compass pixels (indices 0, 4, 8, 12). The scores keep the original
  bisection (`bmin = b, bmax = 255`, same update and stop rule), with each step's tree
  replaced by the same compact test. Equivalence was verified exhaustively: every tree
  reads each circle pixel only through `> cb` and `< c_b` with `cb >= c_b` (`b >= 0`),
  so its input space is the 3^16 = 43,046,721 brighter/darker/similar states; the four
  original trees (FAST-9 detection, FAST-9 score, OAST 9-16 detection, OAST 9-16 score),
  compiled verbatim from the original source, give exactly the decision of this compact
  test (and of this module's detection kernel) for all of them: 0 mismatches, 46,658 corner
  states per tree. Since the score bisection is identical code whose only data-dependent step
  is that decision, the scores are identical for every input with `b >= 0`; the check
  also compares the verbatim original score functions with this port on 4,000,000 random
  patches and start thresholds (0 mismatches).
* The `stride` argument of the FAST functions is dropped: images are contiguous numpy
  arrays and the driver passes `stride = width`. The threshold argument `b` of the
  FAST/OAST functions is read from the Config (`FAST_9_THRESHOLD`, `AST_THR_16`).
* A threshold `b < 0` raises `ValueError`: then `cb < c_b` and a pixel can be both
  "brighter" and "darker", so the result would depend on the order of the generated
  comparisons. `b` above `INT_MAX - 255` (`*p + b` overflows `int`) also raises
  `ValueError`.
* The original keeps its OAST/NMS result buffers in file-static `malloc` blocks that are
  reused (and overwritten) by the next call; this port returns new arrays.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| CORNER_DETECTION:2 | 3/3 | 0.542 | 0.838 | **1.55** | 1485 |
| CORNER_DETECTION:3 | 3/3 | 0.530 | 0.649 | 1.22 | 1363 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

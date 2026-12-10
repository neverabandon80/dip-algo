# Stereo matching (window based)

`dip_algo.motion_stereo.stereo_matching` · [All algorithms](../../README.en.md#algorithms)

For every window of one image, searches the most similar window on the same row of the other image. The horizontal offset is the disparity.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_stereo_matching_using_local_search` | `RunStereoMatchingUsingLocalSearch`: best zero-mean normalized cross correlation. | STEREO_MATCHING:1 |
| `run_stereo_matching_using_ncc` | `RunStereoMatchingUsingNCC`: normalized cross correlation. | STEREO_MATCHING:2 |
| `run_stereo_matching_using_mad` | `RunStereoMatchingUsingMAD`: mean absolute difference. Arguments and results as `run_stereo_matching_using_ncc`. | STEREO_MATCHING:3 |
| `run_stereo_matching_using_sad` | `RunStereoMatchingUsingSAD`: sum of absolute differences. Arguments and results as `run_stereo_matching_using_ncc`. | STEREO_MATCHING:4 |
| `run_stereo_matching_using_ssd` | `RunStereoMatchingUsingSSD`: sum of squared differences. Arguments and results as `run_stereo_matching_using_ncc`. | STEREO_MATCHING:5 |
| `run_stereo_matching_using_nssd` | `RunStereoMatchingUsingNSSD`: normalized sum of squared differences. Arguments and results as `run_stereo_matching_using_ncc`. | STEREO_MATCHING:6 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.stereo_matching.<function>)`).

## Example

```python
import cv2
from dip_algo.motion_stereo.stereo_matching import run_stereo_matching_using_sad

left = cv2.imread("left.png", cv2.IMREAD_GRAYSCALE)
right = cv2.imread("right.png", cv2.IMREAD_GRAYSCALE)
first, second = run_stereo_matching_using_sad(left, right)
print(first.shape, second.shape)
```

## Parameters

### `StereoMatchingConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `WINDOW_WIDTH` | int | `5` | Width of the matching window of case 1, odd (header comment). |
| `WINDOW_HEIGHT` | int | `5` | Height of the matching window of case 1, odd (header comment). |
| `SEARCH_RANGE_MIN` | int | `-30` | First disparity searched by case 1 (header comment). |
| `SEARCH_RANGE_MAX` | int | `50` | End of the disparities searched by case 1, exclusive (header comment). |
| `TARGET_WINDOW_SIZE` | int | `5` | Side of the matching window of cases 2 to 6, odd; the header suggests 9 for case 2 and 5 for the others (header comment). |
| `SEARCH_WINDOW_SIZE` | int | `23` | Half of it plus half the matching window is the margin without matches of cases 2 to 6, at least 20 (from code). |
| `CORRELATION_THRESHOLD` | float | `0.7` | Case 2 accepts a match above this correlation (from code). |
| `MAD_MIN_DIFF_THRESHOLD` | float | `20.0` | Case 3 accepts a match below this difference (from code). |
| `SAD_MIN_DIFF_THRESHOLD` | float | `520.0` | Case 4 accepts a match below this difference (from code). |
| `SSD_MIN_DIFF_THRESHOLD` | float | `10640.0` | Case 5 accepts a match below this difference (from code). |
| `NSSD_MIN_DIFF_THRESHOLD` | float | `0.01` | Case 6 accepts a match below this difference (from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Case 1 matches windows of the *second* image against the first one, and clamps the column in the
  first image to `width - WINDOW_WIDTH // 2`, so its last column is never used with the defaults.
* Cases 2 to 6 search only 10 columns to the left on the same row; `SEARCH_WINDOW_SIZE` only sets
  the unmatched margin. A matched pixel of the second image is not matched again, so the result
  depends on the scan order.
* Cases 2 to 6 draw `abs(disparity - max) + 1` at the pixels marked as matched in the *second*
  image, but take the disparity stored for the *first* image at the same position.
* Case 2 uses the absolute value of the correlation, so inverted windows match too.

## Differences and limits

Case 2 reads an uninitialized variable for a window without any
contrast; the port uses a correlation of 0 (no match). Where the original ends the program because
a correlation exceeds 1 by rounding (typically exactly equal windows), the port raises `ValueError`.

* `run_stereo_matching_using_ncc` raises `ValueError` if a correlation exceeds 1 by rounding. This can happen when both images contain the same window, for example when the same image is passed twice.

## Implementation

The window sums of gray levels are integers, so they are computed in any convenient
order (box sums, one window offset at a time over a whole row); everything computed in `double`
keeps the original's operation order (no fastmath).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| STEREO_MATCHING:1 | 3/3 | 1487.157 | 218.022 | 0.15 | 835 |
| STEREO_MATCHING:2 | 3/3 (c) | 244.851 | 53.855 | 0.22 | 1216 |
| STEREO_MATCHING:3 | 3/3 | 104.056 | 11.182 | 0.11 | 864 |
| STEREO_MATCHING:4 | 3/3 | 103.657 | 11.068 | 0.11 | 858 |
| STEREO_MATCHING:5 | 3/3 | 101.503 | 10.067 | 0.10 | 867 |
| STEREO_MATCHING:6 | 3/3 | 115.787 | 27.922 | 0.24 | 881 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(c) The original reads memory it did not set, so the port is compared with a run of the original in which that memory is 0.

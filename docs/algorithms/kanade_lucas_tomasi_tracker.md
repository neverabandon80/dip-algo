# KLT feature tracker

`dip_algo.motion_stereo.kanade_lucas_tomasi_tracker` · [All algorithms](../../README.en.md#algorithms)

Selects the points with the largest minimum eigenvalue of the gradient matrix, then finds each of them in the second image by iterative matching on an image pyramid.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `select_good_features` | `SelectGoodFeatures`: the `FEATURE_NUM` best features of a uint8 gray image. | - |
| `track_feature_points` | `TrackFeaturePoints`: track the features of `ref_gray` with `val >= 0` to `tar_gray`. | - |
| `draw_features` | `SaveFeatureImageToBMP` without the file: a copy of the BGR image with a black circle of radius 3 around every feature with `val >= 0`. | - |
| `run_klt_tracker` | `RunKLTTracker`: select features in the first image and track them to the second one. | KLT_TRACKER:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.kanade_lucas_tomasi_tracker.<function>)`).

## Example

```python
import cv2
from dip_algo.motion_stereo.kanade_lucas_tomasi_tracker import select_good_features, track_feature_points

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
xy, val = select_good_features(ref)
new_xy, status = track_feature_points(ref, tar, xy, val)
print((status >= 0).sum(), "features tracked")
```

## Parameters

### `KanadeLucasTomasiTrackerConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `FEATURE_NUM` | int | `100` | Number of features to select (header comment). |
| `mindist` | int | `10` | Minimum distance between features (header comment). |
| `window_size` | int | `7` | Side of the tracking window; made odd and at least 3 (from code). |
| `min_eigenvalue` | int | `1` | Smallest eigenvalue allowed for selecting, at least 1 (header comment). |
| `min_determinant` | float | `0.01` | Threshold of the determinant for determining lost features (header comment). |
| `min_displacement` | float | `0.1` | Threshold for stopping tracking when the position changes little (header comment). |
| `max_iterations` | int | `10` | Threshold for stopping tracking when there are too many iterations (header comment). |
| `max_residue` | float | `10.0` | Threshold for stopping tracking when the residue, the mean absolute difference of the two windows, is large (header comment). |
| `grad_sigma` | float | `1.0` | Sigma of the gradient kernels (from code). |
| `smooth_sigma_fact` | float | `0.1` | Sigma of the smoothing as a fraction of `window_size` (from code). |
| `pyramid_sigma_fact` | float | `0.9` | Sigma of the pyramid smoothing as a fraction of the subsampling (from code). |
| `step_factor` | float | `1.0` | Size of the Newton steps; 2.0 comes from the equations, 1.0 seems to avoid overshooting (header comment). |
| `nSkippedPixels` | int | `0` | Number of pixels skipped when finding features (header comment). |
| `smoothBeforeSelecting` | bool | `True` | Whether to smooth the image before selecting features (header comment). |
| `search_range` | int | `15` | Largest expected motion in pixels; sets the number of pyramid levels and their subsampling (from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* No feature is selected within 24 pixels of the image border (defaults), so an image of 48 pixels
  or less per side has none.
* A feature whose 10th iteration converges still counts as `KLT_MAX_ITERATIONS`.
* A kernel is recomputed only if sigma changes by more than 0.05.
* A feature lost with a small determinant at the coarse level is tested against the border with its
  coarse coordinates, so it is mostly reported as `KLT_OOB`.

## Differences and limits

Not ported, as the original's settings never run it: the affine consistency check, the lighting
insensitive mode, the sequential mode and the replacement of lost features. The original also saves
its smoothed, gradient and pyramid images as BMP files for inspection; the port writes no files.

If a pyramid level is narrower than a kernel radius (image sides
below 12 with the defaults) the original writes outside its buffers; the port raises `ValueError`.

## Implementation

Numba loops in C `float` (float32) precision in the original's operation order (no
fastmath); the convolutions and window sums add one term at a time over a whole row, which keeps
the order of the additions of every pixel. The original's own quicksort is kept because it decides
the order of features with equal values. Circles are drawn with `cv2.circle`.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| KLT_TRACKER:1 | 3/3 | 68.938 | 22.710 | 0.33 | 1941 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

The C++ time includes the conversion of work images to 0..255.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

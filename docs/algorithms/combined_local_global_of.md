# Combined local-global optical flow

`dip_algo.motion_stereo.combined_local_global_of` · [All algorithms](../../README.en.md#algorithms)

Computes a flow vector for every pixel with the combined local-global model on an image pyramid. The flow of each coarse level starts the next finer one.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `calculate_flow` | Dense flow `(u, v)` from `ref_gray` to `tar_gray`, float64, in pixels. | - |
| `run_combined_local_global_optical_flow` | `RunCombinedLocalGlobalOpticalFlow`: CLG optical flow and its two display images. | OPTICAL_FLOW:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.combined_local_global_of.<function>)`).

## Example

```python
import cv2
from dip_algo.motion_stereo.combined_local_global_of import run_combined_local_global_optical_flow

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
*_, u, v = run_combined_local_global_optical_flow(ref, tar)
print(u.mean(), v.mean())  # mean horizontal and vertical motion in pixels
```

## Parameters

### `CombinedLocalGlobalOFConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `CLG_OF_ALPHA` | float | `200.0` | Weight of the flow smoothness, above 0 (from code). |
| `CLG_OF_RHO` | float | `5.0` | Sigma of the Gaussian over the motion tensor; 0 turns it off (from code). |
| `CLG_OF_SIGMA` | float | `1.0` | Sigma of the Gaussian over the input images; below 0.4 it is off (from code). |
| `CLG_OF_ITER_NUM` | int | `200` | Maximum number of iterations per pyramid level; 0 means an eighth of the level's pixel count (from code). |
| `SCALE_FACTOR` | float | `0.65` | Size ratio of two pyramid levels, between 0 and 1 (constant in the function, from code). |
| `N_SCALES` | int | `3` | Number of pyramid levels (constant in the function, from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* A pyramid level stops after one iteration when its first RMS change is 0.99 or more: the
  convergence test compares it with the start value 1.0.
* The Gaussian radius is `int(2 * sigma)`: the window size 2.5 is stored in an `int`. The left
  and top borders mirror without repeating the edge pixel, the right and bottom ones repeat it.
* The bicubic interpolation picks the row above or below from the sign of the *horizontal*
  coordinate, and left of or above the image it extrapolates instead of clamping the position.
* The display images store `int(flow * 255 + 0.5)` clamped to 0..255, so a motion of 1 pixel or
  more is 255 and a negative one is 0. Use the returned `u` and `v` for the flow itself.

## Differences and limits

If the coarsest pyramid level is smaller than a Gaussian kernel
(below 26 pixels per side with the defaults) the original exits or reads outside its buffer; the
port raises `ValueError`.

## Implementation

Numba loops in `double` in the original's operation order (no fastmath). The Gaussian
adds its terms one kernel coefficient at a time over a whole row, which keeps the order of the
additions of every pixel and lets the loops be vectorized.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| OPTICAL_FLOW:1 | 3/3 | 328.163 | 243.410 | 0.74 | 3441 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* An Implementation of Combined Local-Global Optical Flow, IPOL (http://www.ipol.im/pub/pre/44/)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

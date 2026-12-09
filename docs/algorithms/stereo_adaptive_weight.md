# Stereo matching (adaptive weights)

`dip_algo.motion_stereo.stereo_adaptive_weight` · [All algorithms](../../README.en.md#algorithms)

Compares patches of the two images with weights that decrease with the distance and the color difference to the patch center, so that patches follow object borders.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_stereo_matching_using_adaptive_weight` | `RunStereoMatchingUsingAdaptiveWeight`: disparity map of a rectified pair. | STEREO_MATCHING:7 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.stereo_adaptive_weight.<function>)`).

## Example

```python
import cv2
from dip_algo.motion_stereo.stereo_adaptive_weight import run_stereo_matching_using_adaptive_weight

left, right = (cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), (180, 120)) for f in ("left.png", "right.png"))
disparity, occlusion, filled = run_stereo_matching_using_adaptive_weight(left, right)
cv2.imwrite("disparity.png", disparity)
```

## Parameters

### `StereoAdaptiveWeightConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `tauCol` | float | `30.0` | Largest color cost (from code). |
| `tauGrad` | float | `2.0` | Largest gradient cost (from code). |
| `alpha` | float | `0.9` | Weight of the gradient cost, 0 to 1; the color cost gets the rest (from code). |
| `gammaCol` | float | `12.0` | Color range of the support weights (from code). |
| `gammaPos` | float | `17.5` | Spatial range of the support weights (from code). |
| `radius` | int | `17` | Radius of the support window (from code). |
| `tol_disp` | int | `1` | Left-right disparity difference up to which a pixel is not occluded (from code). |
| `sigma_space` | float | `9.0` | Spatial sigma of the weighted median that fills occlusions (from code). |
| `sigma_color` | float | `25.5` | Color sigma of that median (from code). |
| `median_radius` | int | `9` | Radius of that median (from code). |
| `DISPARITY_MIN` | int | `-12` | Smallest disparity, 0 or below (from code). |
| `DISPARITY_MAX` | int | `-4` | Largest disparity, inclusive (from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

The weights combine the support of the first image only. The
original also fills the support weights of the second image (a preprocessor condition inverted from
the IPOL code), but its combination method never uses them, so they do not change the result and the
port does not compute them.

## Implementation

Numba loops in C `float` (float32) precision. The weighted costs add one window offset
at a time over a whole row, which keeps the order of the additions of every pixel (no fastmath) and
lets the loops be vectorized.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| STEREO_MATCHING:7 | 3/3 | 9406.765 | 1264.075 | 0.13 | 3022 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* Bilaterally Weighted Patches for Disparity Map Computation, IPOL (http://www.ipol.im/pub/art/2015/123/article.pdf)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

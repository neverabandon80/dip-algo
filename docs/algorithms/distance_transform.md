# Distance transform

`dip_algo.morphology.distance_transform` · [All algorithms](../../README.en.md#algorithms)

Applies the lower-envelope distance transform of Felzenszwalb and Huttenlocher to the pixel values, takes the square root and stretches the result to 0..255. The original program feeds it a binary image.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_distance_transform_using_sampled_function` | `RunDistanceTransformUsingSampledFunction`: squared-distance transform of a sampled function. | DISTANCE_TRANSFORM:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.morphology.distance_transform.<function>)`).

### Function notes

**`run_distance_transform_using_sampled_function`**: The intensity values are the sampled function `f`; the result is
`sqrt(min_q (f(q) + |p - q|^2))` computed with two separable 1D passes (by default with
the original's column-indexing quirk, see Compat) and normalized to 0..255 with the
original's min/max search (by default).

## Example

```python
import cv2
from dip_algo.morphology.distance_transform import run_distance_transform_using_sampled_function
from dip_algo.segmentation.image_binarization import run_fixed_thresholding

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
binary = run_fixed_thresholding(image, 127)
cv2.imwrite("result.png", run_distance_transform_using_sampled_function(binary))
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_distance_transform_using_sampled_function` | `compat` | Compat | `'original'` | `"original"` (default, behavior of the original) or `"fixed"` (corrected behavior, see Compat). |

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Sampled function: the "column" pass indexes the row-major buffer as `x*height + y`,
  so it actually transforms `width` consecutive runs of `height` pixels of the flat
  buffer (the image reinterpreted as a (width, height) array), not image columns.
  The result is therefore not the distance transform of the image, at 720x480 as well.
  Compared with a brute-force evaluation of the definition (normalized in the same way):
  17.2% of the pixels differ for a 720x480 binary image (dark shapes, largest difference
  240), 96.4% for a 720x480 image with 1% isolated zeros and 85-89% for random binary images
  of 7x5, 16x9 and 33x17. The same 1D transform applied to real columns (`compat="fixed"`)
  gives no difference.
* Sampled function: the min/max search is `if (v >= max) max = v; else if (v < min)
  min = v;` starting from `min = 100000, max = -100000`. A pixel that is a new
  maximum is never considered for the minimum, so the minimum can be missed (it stays
  100000 for a non-decreasing scan, e.g. a constant image). The normalization then uses
  these values; out-of-range results go through `SAT_UCHAR`.

## Original vs fixed

These functions keep the behavior of the original by default. `compat="fixed"` gives the corrected behavior. The corrections are checked by hand-computed small inputs and by an independent evaluation of the same definition (tests/fixed).

| Function | `compat="original"` (default) | `compat="fixed"` |
|---|---|---|
| `run_distance_transform_using_sampled_function` | Runs the column pass on `width` consecutive runs of `height` pixels of the row-major buffer (the image read as a (width, height) array), so the result is not the distance transform of the image (see below). It also finds the minimum for the normalization with `if (v >= max) max = v; else if (v < min) min = v;`, which never tests a new maximum as the minimum: when the values never decrease in scan order (for example a vertical ramp or a one-row horizontal ramp), the minimum stays 100000 and the scaling is wrong. | Runs the column pass on the image columns, which gives the distance transform of the definition, and normalizes with the true minimum and maximum (a constant result gives 0, the original's `minVar == maxVar` branch). |

## Differences and limits

Its sampled-function work buffers are allocated for
`VIDEO_WIDTH x VIDEO_HEIGHT` (720x480 pixels, 1D buffer of max(720, 480) entries), so larger
inputs overflow them. This port allocates them for the input size and has no size limit.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| DISTANCE_TRANSFORM:1 | 5/5 | 5.351 | 4.780 | 0.89 | 753 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* "Distance Transforms of Sampled Functions" (http://cs.brown.edu/~pff/dt)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

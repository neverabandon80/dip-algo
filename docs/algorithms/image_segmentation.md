# Color segmentation

`dip_algo.segmentation.image_segmentation` · [All algorithms](../../README.en.md#algorithms)

Clusters the colors of the image. The number of clusters is the number of color bins (8 bins, each channel below or above 128) that hold some but less than 10 % of the pixels.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `color_segmentation_using_kmeans` | Segment a color image with K-means on (R, G, B), K chosen from 3-bit color bins. | IMAGE_SEGMENTATION:5 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.segmentation.image_segmentation.<function>)`).

### Function notes

**`color_segmentation_using_kmeans`**: K is the number of 3-bit color bins (channel >= 128) holding more than 0 and less
than `max_bin_ratio` of the pixels. Initialization and the convergence test follow the
original's (buggy) logic, see the module docstring. In the original driver the
input is the half-size color frame.

## Example

```python
import cv2
from dip_algo.segmentation.image_segmentation import color_segmentation_using_kmeans

image = cv2.imread("input.png")  # BGR
result, iterations = color_segmentation_using_kmeans(image)
print(iterations, "iterations")
cv2.imwrite("result.png", result)
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `color_segmentation_using_kmeans` | `max_bin_ratio` | float | `0.1` | Color bins with at least this share of the pixels get no cluster (constant in the function, from code). |

## Details

`color_segmentation_using_kmeans` - K-means on the RGB values (Numba).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

The original contains several bugs that determine its output. They are reproduced on
purpose and marked "Original quirk" in the comments:

* K-means: the initial cluster centers are overwritten with pixel *counts* instead of
  means, and the convergence test needs all three components of a center to change.
  If no 3-bit color bin holds between 0 % and 10 % of the pixels there is no cluster and
  the original dereferences an empty table (crash); this port raises `ValueError`.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_SEGMENTATION:5 | 4/4 | 43.644 | 31.903 | 0.73 | 3203 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

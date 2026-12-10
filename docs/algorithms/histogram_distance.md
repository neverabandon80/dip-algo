# Histogram distance

`dip_algo.metrics.histogram_distance` · [All algorithms](../../README.en.md#algorithms)

Compares the 256-bin gray histograms of two images. `comparison_method` (1 to 7) selects the measure.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `assess_quality_using_various_histogram_distance_method` | Distance of the normalized histograms. | IMAGE_QUALITY_ASSESSMENT:10 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.metrics.histogram_distance.<function>)`).

## Example

```python
import cv2
from dip_algo.metrics.histogram_distance import assess_quality_using_various_histogram_distance_method

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
for method in range(1, 8):
    print(method, assess_quality_using_various_histogram_distance_method(ref, tar, method))
```

## Parameters

### `HistogramDistanceConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `L1_NORM_SCALE_FACTOR` | int | `1000` | Factor applied to the L1 distance (header comment). |
| `L2_NORM_SCALE_FACTOR` | int | `1000000` | Factor applied to the L2 distance (header comment). |
| `CHI_SQUARED_SCALE_FACTOR` | int | `10` | Factor applied to the chi-squared distance (header comment). |
| `BHATTACHARYYA_SCALE_FACTOR` | int | `10` | Factor applied to the Bhattacharyya distance (header comment). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `assess_quality_using_various_histogram_distance_method` | `comparison_method` | one of [1, 2, 3, 4, 5, 6, 7] | required | 1 = L1 norm, 2 = L2 norm, 3 = chi-squared, 6 = Bhattacharyya distance (0 is most similar, multiplied by the scale factors), 4 = intersection, 5 = correlation, 7 = Bhattacharyya coefficient (1 is most similar). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package; pass the already reduced images.

## Implementation

A Numba loop over the 256 bins in `double`, in the original's order. No OpenCV
(`cv2.compareHist` uses `float` histograms and other scales).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_QUALITY_ASSESSMENT:10 | 5/5 | 1.169 | 0.956 | 0.82 | 1198 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

The C++ times include copying an image and drawing the score as text.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

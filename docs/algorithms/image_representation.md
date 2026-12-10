# Global gray statistics

`dip_algo.metrics.image_representation` · [All algorithms](../../README.en.md#algorithms)

Global gray statistics: the mean, standard deviation, minimum, maximum, sum and pixel ratios of all pixels of a gray image. The module keeps the name of the original class (ImageRepresentation); it contains no image representation or feature code.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `get_global_avg_in_image` | Mean gray value. | IMAGE_REPRESENTATION:10 |
| `get_global_std_dev_in_image` | Population standard deviation. | IMAGE_REPRESENTATION:10 |
| `get_global_min_intensity_in_image` | Minimum gray value. | IMAGE_REPRESENTATION:11 |
| `get_global_max_intensity_in_image` | Maximum gray value. | IMAGE_REPRESENTATION:11 |
| `get_global_intensity_sum` | Sum of the gray values. | IMAGE_REPRESENTATION:11 |
| `get_global_pixel_percentage` | Percentage of pixels at or above a threshold. | IMAGE_REPRESENTATION:12 |
| `get_global_black_and_white_percentage` | Percentages of the pixels that are 0 and 255. | IMAGE_REPRESENTATION:13 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.metrics.image_representation.<function>)`).

## Example

```python
import cv2
from dip_algo.metrics.image_representation import get_global_avg_in_image, get_global_std_dev_in_image

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
print(get_global_avg_in_image(image), get_global_std_dev_in_image(image))
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `get_global_pixel_percentage` | `intensity_threshold` | int | `128` | 0 to 255 (the driver uses 128). |

## Details

Every function takes a uint8 gray image (H, W):

  10 `get_global_avg_in_image`, `get_global_std_dev_in_image`
  11 `get_global_min_intensity_in_image`, `get_global_max_intensity_in_image`,
  `get_global_intensity_sum`
  12 `get_global_pixel_percentage`
  13 `get_global_black_and_white_percentage`

The driver draws the values as text on a copy of the input; the drawing is not ported. The local
binary patterns (case 2) are in `edges_features.local_binary_pattern`, the Gaussian convolutions in
`filtering.gaussian_convolution` (case 23) and `filtering.exact_gaussian` (case 24).

## Implementation

Integer statistics with NumPy, the float32 sum of the standard deviation as a
Numba loop in the original's order (no fastmath): it loses precision over many pixels, as in the
original.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_REPRESENTATION:10 | 5/5 | 0.581 | 0.456 | 0.78 | 237 |
| IMAGE_REPRESENTATION:11 | 5/5 | 0.614 | 0.113 | 0.18 | 0 |
| IMAGE_REPRESENTATION:12 | 5/5 | 0.239 | 0.027 | 0.11 | 0 |
| IMAGE_REPRESENTATION:13 | 5/5 | 0.264 | 0.048 | 0.18 | 0 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

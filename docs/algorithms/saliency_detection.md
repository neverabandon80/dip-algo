# Saliency detection

`dip_algo.edges_features.saliency_detection` · [All algorithms](../../README.en.md#algorithms)

Produces a map that is bright where the image stands out from its surroundings: center-surround contrast, maximum symmetric surround, and frequency-tuned saliency.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_salient_region_detection_using_vsfs` | Saliency map from visual saliency features. | SALIENCY_DETECTION:1 |
| `run_fast_saliency_detection_using_maximum_symmetric_surround` | Maximum symmetric surround saliency. | SALIENCY_DETECTION:3 |
| `run_fast_saliency_detection_using_frequency_domain_analysis` | Frequency-tuned saliency. | SALIENCY_DETECTION:4 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.saliency_detection.<function>)`).

### Function notes

**`run_salient_region_detection_using_vsfs`**: The image is converted to gray (`cv2.cvtColor` BGR2GRAY for color input), smoothed
twice with a 3x3 Gaussian (replicated border, as the `cvSmooth` wrapper does) and
integrated (`cv2.integral`, int32). For each of `SCALE_NUMBER` neighborhoods the
mean of the surrounding window (excluding the center pixel) gives an on-center
(pixel - mean) and off-center (mean - pixel) contrast; the scales are summed,
normalized per polarity and finally on + off is normalized to 0..255.

The original keeps 720x480 work images, so it only runs on 720x480 input (other
sizes fail in `cvCvtColor`); the port behaves as if those images had the input
size, which reproduces the original exactly at 720x480.

**`run_fast_saliency_detection_using_maximum_symmetric_surround`**: Single-precision Lab conversion with the original's rounded constants, a 3x3
[1 2 1] smoothing, and for each pixel the squared Lab distance between the smoothed
pixel and the mean of the largest window centered on it that fits in the image
(from float integral images). Min/max normalized to 0..255 with rounding.

**`run_fast_saliency_detection_using_frequency_domain_analysis`**: Single-precision Lab conversion (rounded constants as in the original), the squared
Lab distance between the 3x3 [1 2 1]-smoothed pixel and the image mean (accumulated
sequentially in float), min/max normalized to 0..255 with rounding.

## Example

```python
import cv2
from dip_algo.edges_features.saliency_detection import run_fast_saliency_detection_using_frequency_domain_analysis

image = cv2.imread("input.png")  # BGR
cv2.imwrite("result.png", run_fast_saliency_detection_using_frequency_domain_analysis(image))
```

## Parameters

### `SaliencyDetectionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `SCALE_NUMBER` | int | `2` | Number of center-surround scales used by `run_salient_region_detection_using_vsfs` (from code), 1..6 (header comment: default 6). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

All float arithmetic keeps the original precision (C `float` -> float32, `double`
-> float64) and operation order; every float32 constant is typed explicitly because
Numba would otherwise promote mixed float32/literal arithmetic to float64.

## Differences and limits

* `run_salient_region_detection_using_vsfs`: the original program supports only 720x480 input; other sizes cannot be compared with it.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| SALIENCY_DETECTION:1 | 1/1 | 12.669 | 6.672 | 0.53 | 767 |
| SALIENCY_DETECTION:3 | 4/4 | 31.361 | 13.663 | 0.44 | 1473 |
| SALIENCY_DETECTION:4 | 4/4 | 29.016 | 12.035 | 0.41 | 1212 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

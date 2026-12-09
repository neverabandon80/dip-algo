# Local binary pattern

`dip_algo.edges_features.local_binary_pattern` · [All algorithms](../../README.en.md#algorithms)

Encodes every pixel by comparing it with its neighbors: the original LBP, the extended LBP, and two center-symmetric variants.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `extract_original_lbp` | 3x3 local binary pattern. | IMAGE_REPRESENTATION:2 |
| `extract_extended_lbp` | Circular LBP, 8 bilinear samples at radius 1. | IMAGE_REPRESENTATION:2 |
| `extract_extended_center_symmetric_lbp` | Extended center-symmetric LBP. | IMAGE_REPRESENTATION:2 |
| `extract_second_order_center_symmetric_ldp` | Second-order center-symmetric local derivative pattern. | IMAGE_REPRESENTATION:2 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.local_binary_pattern.<function>)`).

### Function notes

**`extract_extended_center_symmetric_lbp`**: The original mixes different neighbor pairs in bits 1 to 3; reproduced.

## Example

```python
import cv2
from dip_algo.edges_features.local_binary_pattern import extract_original_lbp

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("result.png", extract_original_lbp(image))
```

## Parameters

None: the functions take only images.

## Details

The original leaves the 1-pixel border of the last three results unwritten (its driver passes
zero-filled buffers); the port returns 0 there.

## Implementation

Numba loops. The sampling positions of the two center-symmetric variants always round
to the 8 direct neighbors, so they are written out. The histograms the original fills and
discards are omitted. No OpenCV.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_REPRESENTATION:2 | 5/5 | 137.738 | 25.030 | 0.18 | 641 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* Original LBP: Ojala et al. (2001)
* Extended LBP: Mdakane and Bergh (2012)
* Extended center-symmetric LBP: Silva et al. (2015)
* Second-order center-symmetric local derivative pattern: Xue et al. (2011)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

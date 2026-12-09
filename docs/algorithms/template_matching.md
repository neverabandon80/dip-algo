# Template matching

`dip_algo.edges_features.template_matching` · [All algorithms](../../README.en.md#algorithms)

Compares the template with every position of the image and returns the position with the highest correlation.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `find_correlation_using_ncc` | Best NCC match of `template` in `image`. | TEMPLATE_MATCHING:1 |
| `find_correlation_using_ngc` | Best NGC match of `template` in `image`. | TEMPLATE_MATCHING:2 |
| `run_template_matching_using_ncc` | NCC template matching with the result drawn. | TEMPLATE_MATCHING:1 |
| `run_template_matching_using_ngc` | NGC template matching with the result drawn. | TEMPLATE_MATCHING:2 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.template_matching.<function>)`).

## Example

```python
import cv2
from dip_algo.edges_features.template_matching import find_correlation_using_ncc

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
image = cv2.resize(image, (180, 120))
template = image[30:62, 40:72]
x, y, score = find_correlation_using_ncc(image, template)
print(x, y, score)
```

## Parameters

None: the functions take only images.

## Details

Two scores, both maximized over every top-left position `(x, y)` with
`0 <= y < H - h` and `0 <= x < W - w` (the last row/column of positions is never
tested, original behavior; with equal sizes no position is tested and the result is
`(0, 0)` with score 0):

* `find_correlation_using_ncc` - normalized cross correlation
  `sum((I - mI)(T - mT)) / sqrt(sum((I - mI)^2) * sum((T - mT)^2))`.
* `find_correlation_using_ngc` - normalized gray-level correlation
  `(n*sum(IT) - sum(I)sum(T))^2 / ((n*sum(I^2) - sum(I)^2) * (n*sum(T^2) - sum(T)^2))`
  (0 when the denominator is below 0.0001).

Only a strictly larger score replaces the best one (first maximum in row-major order
wins; NaN scores never win). All sums are accumulated sequentially in C `float`
(float32) in the original order, `sqrt` is the float overload (`sqrtss`), and the
NGC denominator test compares in double. The search loops are Numba loops mirroring the
C code. `run_template_matching_using_ncc` / `run_template_matching_using_ngc`
additionally draw the match rectangle with OpenCV (`cvRectangle`, green, thickness 2)
on a copy of the display image, which is what the original shows.

`TemplateMatchingConfig.h` defines only the `Points`/`Rects` structs and no
parameters, so there is no Config dataclass.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| TEMPLATE_MATCHING:1 | 2/2 | 0.513 | 0.531 | 1.04 | 323 |
| TEMPLATE_MATCHING:2 | 2/2 | 0.248 | 0.272 | 1.10 | 268 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

The common input has two images of the same size, so no search takes place. With a 720x480 image and a 32x32 template: NCC 542.0 / 517.4 ms (C++ / Python, ratio 0.95), NGC 295.1 / 277.9 ms (ratio 0.94).

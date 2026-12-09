# Gaussian convolution survey

`dip_algo.filtering.gaussian_convolution` · [All algorithms](../../README.en.md#algorithms)

Eight algorithms that approximate the same Gaussian blur: FIR filtering, repeated box and extended box filters, stacked integral images, three recursive filters and the DCT.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_finite_impulse_response_filtering` | Truncated Gaussian FIR filter. | IMAGE_REPRESENTATION:23 |
| `run_box_filtering` | One box filter pass. | IMAGE_REPRESENTATION:23 |
| `run_extended_box_filtering` | One extended box filter pass. | IMAGE_REPRESENTATION:23 |
| `run_stacked_integral_image_filtering` | Three stacked box filters of a cumulative sum. | IMAGE_REPRESENTATION:23 |
| `run_alvarez_mazorra_recursive_filtering` | One Alvarez-Mazorra recursive filter pass, adjusted q. | IMAGE_REPRESENTATION:23 |
| `run_deriche_recursive_filtering` | Deriche recursive filter of order 3. | IMAGE_REPRESENTATION:23 |
| `run_vliet_young_verbeek_recursive_filtering` | Vliet-Young-Verbeek recursive filter of order 3. | IMAGE_REPRESENTATION:23 |
| `run_discrete_cosine_transform_filtering` | Gaussian convolution in the DCT domain. | IMAGE_REPRESENTATION:23 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.gaussian_convolution.<function>)`).

## Example

```python
import cv2
from dip_algo.filtering.gaussian_convolution import run_deriche_recursive_filtering

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
cv2.imwrite("result.png", run_deriche_recursive_filtering(half))
```

## Parameters

### `GaussianConvolutionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `SIGMA` | float | `5.0` | Standard deviation of the Gaussian (constant in each function, from code). |
| `TOL` | float | `0.01` | Accuracy of the truncation (FIR) and of the boundary handling (recursive filters) (constant in each function, from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Every result is stored as `round(value) + 128` clamped to 0..255, so gray levels of 127 and
  above are all 255.
* The FIR radius lacks the inverse error function of the published formula: with the default
  sigma 5 and tolerance 0.01 it is 1, which makes the filter a 3x3 one.

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package; pass the already reduced image.

## Implementation

The coefficients are computed in Python; each 1D filter is a Numba line kernel in
`double` in the original's operation order (no fastmath), applied to the rows and then to the
rows of the transposed image. Only the filter orders the original uses are ported (box and
extended box K = 1, stacked integral images K = 3, Alvarez-Mazorra K = 1, Deriche and
Vliet-Young-Verbeek K = 3). The DCT uses `numpy.fft`; its rounding differs from FFTW's in the
last bits, which the uint8 results round away unless a value ties at x.5.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_REPRESENTATION:23 | 5/5 | 10.194 | 7.903 | 0.78 | 2262 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

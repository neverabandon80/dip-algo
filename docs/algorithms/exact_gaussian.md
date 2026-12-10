# Exact Gaussian scale space

`dip_algo.filtering.exact_gaussian` · [All algorithms](../../README.en.md#algorithms)

Four ways to compute a Gaussian blur. The sampled kernel and Lindeberg functions return the result of one large smoothing and of several small ones.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_sampled_gaussian_kernel_convolution` | Convolution with a sampled Gaussian kernel. | IMAGE_REPRESENTATION:24 |
| `run_lindeberg_smoothing` | Lindeberg's discrete scale-space smoothing. | IMAGE_REPRESENTATION:24 |
| `run_discrete_fourier_transform_convolution` | Periodic Gaussian convolution in the DFT domain. | IMAGE_REPRESENTATION:24 |
| `run_discrete_cosine_transform_convolution` | Gaussian convolution in the DCT domain, mirrored border. | IMAGE_REPRESENTATION:24 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.exact_gaussian.<function>)`).

## Example

```python
import cv2
from dip_algo.filtering.exact_gaussian import run_sampled_gaussian_kernel_convolution

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
direct, iterated = run_sampled_gaussian_kernel_convolution(half)
cv2.imwrite("result.png", direct)
```

## Parameters

### `ExactGaussianConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `DFT_GAUSSIAN_SIGMA` | float | `4.0` | Sigma of the DFT convolution (from code). |
| `DCT_GAUSSIAN_SIGMA` | float | `4.0` | Sigma of the DCT convolution (from code). |
| `SIGMA` | float | `4.0` | Sigma of one iteration of the sampled-kernel and Lindeberg smoothing (constant in the function, from code). |
| `ITERATIONS` | int | `2` | Number of iterations; the direct result uses `sqrt(ITERATIONS) * SIGMA` (constant in the function, from code). |
| `KERNEL_SIZE_FACTOR` | int | `3` | Kernel radius in multiples of sigma (constant in the function, from code). |
| `LINDEBERG_GAMMA` | float | `0.5` | Weight of the 4-neighbor Laplacian, 0 to 1 (constant in the function, from code). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

Every result is stored as `round(value) + 128` clamped
to 0..255, so gray levels of 127 and above are all 255.

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package; pass the already reduced image.

For an image side shorter than half the kernel radius the original
reads outside its buffer; the port mirrors as often as needed.

## Implementation

Numba loops in `double` in the original's operation order (no fastmath); the
Laplacian needs only a 1-pixel mirrored border, so the original's 50-pixel one is not built. The
FFTW transforms are computed with `numpy.fft`; their rounding differs from FFTW's in the last
bits, which the uint8 results round away unless a value ties at x.5.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_REPRESENTATION:24 | 5/5 (d) | 617.785 | 135.518 | 0.22 | 3116 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(d) Part of the output depends on unset memory in the original and is not compared.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

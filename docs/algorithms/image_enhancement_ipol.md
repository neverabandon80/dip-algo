# Image enhancement (IPOL)

`dip_algo.enhancement.image_enhancement_ipol` · [All algorithms](../../README.en.md#algorithms)

Enhancement methods that derive from articles of Image Processing On Line (http://www.ipol.im): piecewise affine equalization, simplest color balance, retinex by the Poisson equation, screened Poisson contrast enhancement, selective contrast adjustment and curvature motions.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_contrast_enhancement_using_pae` | Piecewise affine histogram equalization. | IMAGE_ENHANCEMENT:22 |
| `run_gray_correction_using_gray_balance` | Simplest color balance of a gray image. | IMAGE_ENHANCEMENT:23 |
| `run_color_correction_using_color_balance` | Simplest color balance of each channel. | IMAGE_ENHANCEMENT:24 |
| `run_non_uniformity_correction_using_midway_equalization` | Final stretch of `RunNonUniformityCorrectionUsingMidwayEqualization`. | IMAGE_ENHANCEMENT:25 |
| `run_gray_scale_retinex_pde` | Retinex Poisson equation solved with a DCT. | IMAGE_ENHANCEMENT:26 |
| `run_gray_contrast_enhancement_using_spe` | Screened Poisson contrast enhancement. | IMAGE_ENHANCEMENT:27 |
| `run_color_contrast_enhancement_using_spe` | Screened Poisson enhancement of each channel. | IMAGE_ENHANCEMENT:28 |
| `improve_quality_using_mean_curvature_motion` | Mean curvature motion. | IMAGE_ENHANCEMENT:29 |
| `improve_quality_using_affine_morphological_scale_space` | Affine morphological scale space. | IMAGE_ENHANCEMENT:30 |
| `improve_quality_using_stack_filtering` | Mean curvature motion of every level set. | IMAGE_ENHANCEMENT:32 |
| `run_selective_contrast_adjustment_using_poisson_equation` | Selective contrast adjustment. | IMAGE_ENHANCEMENT:34 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.image_enhancement_ipol.<function>)`).

### Function notes

**`run_non_uniformity_correction_using_midway_equalization`**: The original's midway equalization has no effect on its output (see the module notes).

API difference from the original: the original's driver reduces the image to half size first.

## Example

```python
import cv2
from dip_algo.enhancement.image_enhancement_ipol import run_color_correction_using_color_balance, run_gray_contrast_enhancement_using_spe

image = cv2.imread("input.png")  # BGR
cv2.imwrite("balance.png", run_color_correction_using_color_balance(image))
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
for k, result in enumerate(run_gray_contrast_enhancement_using_spe(gray)):
    cv2.imwrite(f"spe_{k}.png", result)
```

## Parameters

### `ImageEnhancementIpolConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `PARTITION_NUM` | int | `5` | Number of subintervals of PAE (header comment; -1 runs a global histogram equalization instead). |
| `MAX_SLOPE` | float | `2.0` | Maximum slope of the PAE segments (header comment: >= 1). |
| `MIN_SLOPE` | float | `0.0` | Minimum slope of the PAE segments (header comment: between 0 and 1). |
| `GRAY_SATURATION_MIN` | float | `0.4` | Percentage of pixels saturated to the minimum, gray balance (header comment; from code: [0, 100)). |
| `GRAY_SATURATION_MAX` | float | `0.4` | Percentage of pixels saturated to the maximum, gray balance (header comment; from code: [0, 100)). |
| `COLOR_SATURATION_MIN` | float | `0.5` | As above for each channel of the color balance (header comment). |
| `COLOR_SATURATION_MAX` | float | `0.5` | As above for each channel of the color balance (header comment). |
| `RETINEX_THRESHOLD` | float | `10.0` | Gradient threshold of the retinex PDE (header comment: 0 to 255). |
| `TRADE_OFF_PARAM` | float | `0.0005` | Screened Poisson trade-off, gray (header comment: [0, 2]). |
| `SATURATION_PER` | float | `0.2` | Saturation percentage of its color balance, gray (header comment: [0, 100]; from code: below 50). |
| `TRADE_OFF_PARAM_COLOR` | float | `0.0005` | Screened Poisson trade-off, color (header comment: [0, 2]). |
| `SATURATION_PER_COLOR` | float | `0.2` | Saturation percentage, color (header comment: [0, 100]; from code: below 50). |
| `NORMALIZED_SCALE_FOR_MCM` | float | `2.0` | Normalized scale of MCM (header comment: positive). |
| `DELTA_T_FOR_MCM` | float | `0.1` | Time step of MCM (header comment: value recommended by the authors). |
| `GRADIENT_T_FOR_MCM` | float | `4.0` | Gradient threshold of MCM (header comment: same). |
| `NORMALIZED_SCALE_FOR_AMSS` | float | `2.0` | Normalized scale of AMSS (header comment: positive). |
| `DELTA_T_FOR_AMSS` | float | `0.1` | Time step of AMSS (header comment: value recommended by the authors). |
| `GRADIENT_T_FOR_AMSS` | float | `4.0` | Gradient threshold of the first AMSS iteration (header comment: same; from code: 1 afterwards). |
| `NORMALIZED_SCALE_FOR_STACK_FILTER` | float | `2.0` | Normalized scale of the stack filter (header comment). |
| `DELTA_T_FOR_STACK_FILTER` | float | `0.5` | Time step of the stack filter (header comment). |
| `GRADIENT_T_FOR_STACK_FILTER` | float | `4.0` | Gradient threshold of the stack filter (header comment). |
| `DARK_REGION_THRESHOLD` | float | `50.0` | Gray level up to which a pixel counts as dark (from code). |
| `GRADIENT_AMPLIFICATION_FACTOR` | float | `3.0` | Gradient gain in dark regions (from code). |
| `GRADIENT_POWER_FUNCTION` | float | `0.8` | Exponent of the global gradient modification (from code). |
| `SATURATION_PERCENTAGE` | float | `0.2` | Saturation percentage of the selective adjustment's color balance (from code: below 50). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_non_uniformity_correction_using_midway_equalization` | `first_pixel` | int | `0` | Value of output pixel (0, 0), which the original never writes (it keeps the caller's buffer). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Midway equalization: the original searches the best sigma on a scratch copy and never
  applies the result, so its output is only the min/max stretch at the end. That search cannot
  influence the output and is omitted. Pixel 0 of the output is never written (see
  `first_pixel`).
* Retinex PDE: only the first row of DCT coefficients is divided by the Poisson eigenvalues;
  all other rows pass through unscaled.
* Color screened Poisson stores `SAT_UCHAR(value + 0.5f)` into a (signed) `char`: saturated
  pixels (255) become 127, the result of GCC's constant folding of `(char)255.0f` (platform
  dependent; 255 was intended).

## Differences and limits

The driver of case 25 first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package;
`run_non_uniformity_correction_using_midway_equalization` takes the already reduced image.

* Never-written `malloc`'ed output values are defined as 0: PAE on a constant image and the
  start value of the stack filter's maximum.

* Results of cases 26 and 34 can differ by 1 where a value ties at x.5. In case 28 the brightest pixel of a channel can be 127 instead of 255 or the reverse (1 to 3 pixels on random inputs). Cases 27, 28 and 34 can differ completely on constant images.

## Implementation

Numba kernels in the original's floating-point types and operation order (no
fastmath, IEEE division). FFTW's real-to-real transforms (REDFT10/01, RODFT10/01) are computed
with `numpy.fft.rfft`/`irfft` in double precision; their rounding differs from FFTW's in the
last bits. The uint8 outputs round this away except where a value ties at x.5, at the saturated
maximum of the color screened Poisson result (255 or 127, see below), and on constant images,
where cases 27, 28 and 34 stretch pure rounding noise to 0..255. Code-shape
changes that keep every value identical: the sorts that only serve to read order statistics
are replaced by a histogram or `numpy.partition`; PAE and the color balances are evaluated
once per gray level; the curvature iterations swap
buffers instead of copying; the thresholded Laplacian uses selections instead of branches.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_ENHANCEMENT:22 | 5/5 | 27.163 | 0.405 | 0.01 | 389 |
| IMAGE_ENHANCEMENT:23 | 5/5 | 0.222 | 0.382 | **1.72** | 743 |
| IMAGE_ENHANCEMENT:24 | 4/4 | 2.328 | 0.903 | 0.39 | 2072 |
| IMAGE_ENHANCEMENT:25 | 5/5 | 519.551 | 0.048 | 0.00 | 430 |
| IMAGE_ENHANCEMENT:26 | 5/5 | 13.491 | 15.480 | 1.15 | 1328 |
| IMAGE_ENHANCEMENT:27 | 5/5 | 69.507 | 10.399 | 0.15 | 1179 |
| IMAGE_ENHANCEMENT:28 | 3/4 (e) | 202.522 | 35.337 | 0.17 | 1165 |
| IMAGE_ENHANCEMENT:29 | 5/5 | 77.316 | 40.342 | 0.52 | 652 |
| IMAGE_ENHANCEMENT:30 | 5/5 | 179.072 | 166.857 | 0.93 | 810 |
| IMAGE_ENHANCEMENT:32 | 5/5 | 3800.393 | 1965.531 | 0.52 | 2858 |
| IMAGE_ENHANCEMENT:34 | 5/5 | 139.925 | 54.668 | 0.39 | 3378 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(e) One small input differs; see [verification](../verification.md#differences).

IMAGE_ENHANCEMENT:25: the original runs a search whose result it never uses; the port omits it, which explains the ratio.

## References

Cited in the comments of the original program:

* `run_contrast_enhancement_using_pae`: Color and Contrast Enhancement by Controlled Piecewise Affine Histogram Equalization (http://www.ipol.im/pub/art/2012/lps-pae/article.pdf)
* `run_gray_scale_retinex_pde`: Retinex Poisson Equation: a Model for Color Perception (http://www.ipol.im/pub/art/2011/lmps_rpe)
* `run_gray_contrast_enhancement_using_spe`, `run_color_contrast_enhancement_using_spe`: Screened Poisson Equation for Image Contrast Enhancement (http://www.ipol.im/pub/art/2014/84/article.pdf)
* `improve_quality_using_mean_curvature_motion`, `improve_quality_using_affine_morphological_scale_space`: Finite Difference Schemes for MCM and AMSS (http://www.ipol.im/pub/art/2011/cm_fds/)
* `improve_quality_using_stack_filtering`: http://www.ipol.im/pub/art/2013/53/article.pdf
* `run_selective_contrast_adjustment_using_poisson_equation`: Selective Contrast Adjustment by Poisson Equation (http://www.ipol.im/pub/art/2013/41/article.pdf)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

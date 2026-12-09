# DCT denoising

`dip_algo.filtering.de_noising` · [All algorithms](../../README.en.md#algorithms)

A 16x16 window slides over every position. Small DCT coefficients of each patch are set to 0, the patch is transformed back, and overlapping patches are averaged.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_de_noising_using_dct` | DCT denoising of a gray image (`RunDeNoisingUsingDCT`, Yu & Sapiro, IPOL 2011). | DE_NOISING:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.de_noising.<function>)`).

### Function notes

**`run_de_noising_using_dct`**: Every 16x16 window (step 1) is transformed with the 2-D DCT, coefficients with
`|c| < THRESHOLD_FACTOR * SIGMA_VAL` are set to zero, the window is transformed
back and the overlapping windows are averaged per pixel; the result is rounded
(`ROUNDING`) and saturated to [0, 255]. All arithmetic is float32 as in the original.

## Example

```python
import cv2
from dip_algo.filtering.de_noising import run_de_noising_using_dct

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
result = run_de_noising_using_dct(half)
cv2.imwrite("result.png", result)
```

## Parameters

### `DeNoisingConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `SIGMA_VAL` | float | `10.0` | Parameter of the DCT denoising (header comment, `DeNoising.h`: "parameter: SIGMA_VAL"). Noise standard deviation `sigma` of the hard threshold `Th = THRESHOLD_FACTOR * sigma` (from code). Converted to float32. |
| `THRESHOLD_FACTOR` | float | `3.0` | Multiplier of `sigma` in the hard threshold; DCT coefficients with `\|c\| < THRESHOLD_FACTOR * SIGMA_VAL` are set to 0 (function-local constant, from code: `float Th = 3*sigma`). Computed in float32. |
| `PATCHSIZE` | int | `16` | Side length of the DCT window and of the fixed 16x16 `DCTbasis` table (from code; also the local `width_p`/`height_p` of `DCTdenoising`). Must be 16: the basis table only exists for 16 (other values -> `ValueError`). Not a CLI option. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

The original code is the IPOL reference implementation (`DCTdenoising`,
`Image2Patches`, `DCT2D16x16`, `DCT1D16`, `Patches2Image`) adapted to one gray
channel. The DCT is hand-written (a 16x16 `const float DCTbasis` table in
`DeNoisingConfig.h`, matrix-vector products in `float`); neither OpenCV nor FFTW is
called, so this port uses no cv2.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* `num_patches = (W - 15) * (H - 15)` is computed in `int` and passed to
  `vector::resize`. If exactly one of `W`/`H` is below 15 it is negative, which
  becomes a huge `size_t` and throws `std::length_error` (`vector::_M_default_append`) -> `ValueError` here.
* If `W < 16` or `H < 16` but `num_patches >= 0` (both below 15, or one equal to
  15), no patch is processed: every pixel is `0 / 0 = NaN`, `ROUNDING` keeps NaN,
  `(int)NaN` is `INT_MIN` on x86-64 and `SAT_UCHAR` maps it to 0. The output is all
  zeros.
* `W * H` and `num_patches` beyond `INT_MAX` overflow `int` (undefined behavior)
  -> `ValueError`.

## Differences and limits

The original's driver first reduces the gray image to
`(W // 2, H // 2)`. That step is not part of this package;
`run_de_noising_using_dct` takes the already reduced image (any size works).

* The original stores all `(W - 15) * (H - 15)` patches (`vector` of 16x16
  `float` vectors, about 1 KB per pixel) and runs forward DCT, threshold and inverse
  DCT as three passes over all patches before aggregating. This port processes one patch
  at a time and adds it to the output sums immediately. Every value and every addition
  order per output pixel is the same, so the result is identical; only memory use and
  speed differ.

## Implementation

A Numba kernel in the original precision (`float32`; `DCTbasis` is the header's decimal literals rounded to double and then to
float, as the C initializer does). Every DCT output is accumulated in the original order
(`out[j] = 0; out[j] += in[i] * basis` for `i = 0..15`); the kernel loops over `i`
outside and `j` inside, which keeps each sum's order and lets LLVM vectorize over `j`.
The patch sums of `Patches2Image` are accumulated in the original patch order.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| DE_NOISING:1 | 4/4 | 2238.878 | 440.679 | 0.20 | 1523 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

The ratio has a structural reason: the port processes one patch at a time, while the original stores all patches.

## References

Cited in the comments of the original program:

* Guoshen Yu and Guillermo Sapiro, "DCT image denoising: a simple and effective image denoising algorithm", Image Processing On Line, 1 (2011). http://dx.doi.org/10.5201/ipol.2011.ys-dct

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

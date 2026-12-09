# Image effects

`dip_algo.basic.image_effect` · [All algorithms](../../README.en.md#algorithms)

Simple effects on a gray image: 3x3 mask effects, block and grid mosaics, dithering, mirroring and random jitter.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `make_embossing_image` | Embossing effect. | IMAGE_EFFECT:1 |
| `make_soften_image` | Soften effect. | IMAGE_EFFECT:6 |
| `make_enhanced_image` | Enhance effect. | IMAGE_EFFECT:7 |
| `make_blurred_image` | Blur effect. | IMAGE_EFFECT:8 |
| `make_dithering_image_using_dither_matrix` | Dithering with a dither matrix. | IMAGE_EFFECT:2 |
| `make_linear_mosaic_image` | Linear mosaic. | IMAGE_EFFECT:3 |
| `make_non_linear_mosaic_image` | Non-linear mosaic: every pixel takes the value of the top-left pixel of its `mask_width x mask_height` block. | IMAGE_EFFECT:4 |
| `make_grid_mosaic_image` | Grid mosaic. | IMAGE_EFFECT:5 |
| `make_mirrored_image` | Mirror effect. | IMAGE_EFFECT:9 |
| `make_simple_jittered_image_using_gray` | Jitter effect. | IMAGE_EFFECT:11 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.basic.image_effect.<function>)`).

### Function notes

**`make_embossing_image`**: A 3x3 emboss mask is applied (result at the mask's top-left pixel, `i < H - 3`,
`j < W - 3`, rounded by `+ 0.5` and clamped; other pixels 0), then the mean of the
input is added to every pixel (truncated, saturated at 255).

**`make_soften_image`, `make_enhanced_image`, `make_blurred_image`**: 3x3 mask (result at the mask's top-left pixel, `i < H - 3`, `j < W - 3`, rounded
by `+ 0.5` and clamped; other pixels 0).

**`make_dithering_image_using_dither_matrix`**: For each `s x s` block starting at `i < H - s`, `j < W - s` (step `s`) the
original writes only the block's top-left output pixel, with
`max(image[i + s - 1][j + s - 1], matrix[s - 1][s - 1])` (see below);
all other pixels are 0.

**`make_linear_mosaic_image`**: Every `mask_width x mask_height` block starting at `i < H - mask_height`,
`j < W - mask_width` is filled with one value; pixels of skipped blocks stay 0.

**`make_grid_mosaic_image`**: Rows and columns at nonzero multiples of `grid_range` become white (255) grid
lines; every other pixel takes the value at the next grid row/column (0 where that
is outside the image).

**`make_simple_jittered_image_using_gray`**: Each pixel `(i, j)` takes the pixel at a random offset (two `rand()` calls per
pixel, row offset first). Sources outside the image read the byte past the image
buffer in the original; it is 0 here. See the module docstring for why practically
every source is outside (`RAND_MAX` = 0x7fff in the original).

## Example

```python
import cv2
from dip_algo.basic.image_effect import make_embossing_image, make_linear_mosaic_image

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("emboss.png", make_embossing_image(image))
cv2.imwrite("mosaic.png", make_linear_mosaic_image(image, mask_width=9, mask_height=9))
```

## Parameters

### `ImageEffectConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `RADIUS_FOR_JITTER` | int | `2` | Jitter radius: each pixel is taken from `(i + di, j + dj)` with `d = (long)((rand() / RAND_MAX - 0.5) * 2 * radius)` (from code). Pixels whose source falls outside the image read the byte past the image buffer (0 here). With the original's `RAND_MAX` (0x7fff, see the module docstring) almost every source falls outside for any radius. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `make_embossing_image` | `method` | one of [0, 1, 2, 3, 4, 5, 6, 7] | `0` | 0 (135 degree, the driver value), 1 (90 degree), 2 (45 degree), 3-7 (rough feel: North, West, South, East, Northeast). |
| `make_soften_image` | `method` | one of [0, 1, 2] | `0` | 0 (all 11 / 99, the driver value), 1 (center 10, others 1, / 18) or 2 (center 4, others 1, / 12). |
| `make_enhanced_image` | `method` | one of [0, 1] | `0` | 0 (Enhance Focus: center 7, corners -1, / 3; the driver value) or 1 (Enhance Detail: center 9, 4-neighbors -1, / 5). |
| `make_blurred_image` | `method` | one of [0, 1] | `1` | 0 (Blur Light: 1 2 1 / 2 2 2 / 1 2 1, / 14) or 1 (Blur Blending: 1 2 1 / 2 4 2 / 1 2 1, / 16; the driver value). |
| `make_dithering_image_using_dither_matrix` | `method` | one of [0, 1, 2] | `0` | 0 (2x2 matrix, the driver value), 1 (4x4) or 2 (5x5). |
| `make_linear_mosaic_image` | `mask_width` | int | `3` | Block width (driver: 3). Must be >= 1. |
| `make_linear_mosaic_image` | `mask_height` | int | `3` | Block height (driver: 3). Must be >= 1. |
| `make_linear_mosaic_image` | `method` | one of [0, 1, 2, 3, 4, 5] | `5` | 0 (pixel (1, 1) of the block), 1 (one random block position, drawn once), 2 (mean, rounded), 3 (labelled "maximum", yields the minimum), 4 (labelled "minimum", yields the maximum), 5 (element `length / 2` of the descending order = median for odd sizes; the driver value). See the module docstring. |
| `make_linear_mosaic_image` | `seed` | int | `1` | `srand` seed of method 1 (from code: replaces the original's `srand(time(&rt))`, whose output changed on every run; default 1 = the reference harness, where `time()` returns 1). Unused by the other methods. |
| `make_non_linear_mosaic_image` | `mask_width` | int | `3` | Block width (driver: 3). Must be nonzero. |
| `make_non_linear_mosaic_image` | `mask_height` | int | `3` | Block height (driver: 3). Must be nonzero. |
| `make_grid_mosaic_image` | `grid_range` | int | `9` | Grid spacing (driver: 9). Must be nonzero. |
| `make_mirrored_image` | `method` | one of [0, 1] | `0` | 0 (left-right flip, the driver value) or 1 (upside-down flip). |
| `make_simple_jittered_image_using_gray` | `seed` | int | `1` | Seed of the glibc `rand()` sequence when `rng` is not given (from code: the original never calls `srand`; a fresh process behaves as `srand(1)`, so the default 1 reproduces the reference outputs). |
| `make_simple_jittered_image_using_gray` | `rng` | GlibcRand \| None | `None` | glibc `rand()` state to draw from instead of `GlibcRand(seed)` (advanced by `2 * H * W` calls); pass the same object to consecutive calls to continue one sequence like the original's global `rand()` state. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* The 3x3 mask effects (emboss, soften, enhance, blur) put the result at the mask's
  top-left pixel and only for `i < H - 3`, `j < W - 3`; the last three rows/columns
  stay 0 (emboss: 0 + mean).
* Emboss: `SAT_UCHAR(avg + resultImage[k])`; the `(unsigned)` cast binds to `avg`
  only, the stored value is the truncated sum, or 255.
* Dithering writes only `resultImage[i*width + j]` (the top-left pixel of each block)
  with the value of the LAST mask position `(maskH - 1, maskW - 1)`:
  `max(image[i + maskH - 1][j + maskW - 1], matrix[maskH - 1][maskW - 1])`. Every other
  pixel stays 0. Blocks start at `i < H - maskH`, `j < W - maskW`.
* Linear mosaic: blocks start at `i < H - maskH`, `j < W - maskW` (the last block row
  and column are skipped even when they fit; skipped pixels stay 0). `SelectSort` sorts
  in DESCENDING order, so method 3 ("maximum", `GetMax` = last element) yields the block
  minimum and method 4 ("minimum") the block maximum; method 5 is element `length / 2`
  of the descending order (the median for odd block sizes).
* Linear mosaic method 1 seeds with `srand(time())` (`time()` = 1 in the reference
  runs, so `seed` = 1) and computes `(int)(maskHeight * rand() / (RAND_MAX + 1.0))`
  with `int` overflow (wrap-around) of the product and `RAND_MAX` = `0x7fff` (see
  below). The resulting mask index is far out of the block for practically every seed;
  the original then reads outside its `malloc`'d block -> `ValueError` here.
* Jitter: `ImageEffect.cpp` sees `RAND_MAX` = `0x7fff` because
  `NoiseRemovalConfig.h` (included before it through `AlgoSetting.h`) redefines
  `RAND_MAX`, while glibc `rand()` returns values up to `2^31 - 1`. The offset
  `(long)((rand() / (float)RAND_MAX - 0.5) * (2 * RADIUS_FOR_JITTER))` is therefore huge
  for almost every call and the pixel is "outside"; the original then reads
  `image[height*width + width]`, past the end of the image buffer (a heap byte, it
  differs between inputs and runs). This port defines that byte as 0,
  so the output is (almost always) all zeros.

## Differences and limits

* Random numbers: `rand()` is reproduced as glibc's `rand()` (TYPE_3 additive
  feedback generator), the generator of the Linux reference build the reference outputs come
  from. The original built with MSVC on Windows uses a different LCG, so outputs of the
  random effects (linear mosaic method 1, jitter) match the Linux reference build, not a
  Windows build.
* Seeds: where the original calls `srand(time(...))` (linear mosaic method 1) its output
  changed on every run; this port is deterministic with `seed` = 1 by default (the
  reference run, where `time()` returns 1) and the seed can be changed with the
  `seed` argument. The jitter never seeds in the original (it continues the process-wide
  `rand()` state; a fresh process behaves as `srand(1)`); it also takes `seed`
  (default 1), or an explicit `GlibcRand` `rng` to continue one sequence across
  calls like the original's global state. The defaults reproduce the reference outputs.
* The jitter's out-of-buffer byte (see above) is defined as 0 instead of reading memory.
* Invalid `method` values raise `ValueError`. (The original uses an all-zero mask for
  the 3x3 effects, writes zeros for the linear mosaic, loops forever for the dithering and
  asserts for the mirror.) Zero `mask_width`/`mask_height`/`grid_range` (division by
  zero or endless loop in the original) and out-of-block mask indices of the linear mosaic
  also raise `ValueError`.

## Implementation

Every per-pixel loop is a Numba kernel mirroring the C loops in C `double`
(the masks are `double` arrays, the mask division `mask / 99.0` etc. is done in
double as in the original). The original calls no OpenCV function, so no cv2 is used.
`rand()` is reproduced by `GlibcRand`.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_EFFECT:1 | 5/5 | 4.806 | 1.311 | 0.27 | 347 |
| IMAGE_EFFECT:2 | 5/5 | 0.381 | 0.090 | 0.24 | 202 |
| IMAGE_EFFECT:3 | 5/5 | 6.012 | 5.624 | 0.94 | 458 |
| IMAGE_EFFECT:4 | 5/5 | 1.386 | 1.405 | 1.01 | 183 |
| IMAGE_EFFECT:5 | 5/5 | 1.318 | 1.247 | 0.95 | 225 |
| IMAGE_EFFECT:6 | 5/5 | 2.110 | 0.696 | 0.33 | 222 |
| IMAGE_EFFECT:7 | 5/5 | 2.273 | 0.700 | 0.31 | 226 |
| IMAGE_EFFECT:8 | 5/5 | 2.166 | 0.688 | 0.32 | 221 |
| IMAGE_EFFECT:9 | 5/5 | 0.193 | 0.106 | 0.55 | 0 |
| IMAGE_EFFECT:11 | 5/5 (c) | 7.308 | 1.367 | 0.19 | 262 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(c) The original reads memory it did not set, so the port is compared with a run of the original in which that memory is 0.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

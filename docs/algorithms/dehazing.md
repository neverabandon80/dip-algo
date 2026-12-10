# Dehazing

`dip_algo.enhancement.dehazing` · [All algorithms](../../README.en.md#algorithms)

Estimates the haze from the dark channel (the minimum of the three colors over a small patch), takes the air light from the channel maxima, and inverts the haze model.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `get_dark_channel` | Dark channel of a BGR image. | DE_HAZING:1 |
| `eal` | Estimate the atmospheric light: the maximum of each channel. | DE_HAZING:1 |
| `et` | Estimate the transmission map. | DE_HAZING:1 |
| `ej` | Recover the scene radiance. | - |
| `run_dehazing_using_dark_channel_prior` | Remove haze with the dark channel prior. | - |

`run_dehzing_using_dark_channel_prior` is a deprecated name of `run_dehazing_using_dark_channel_prior` (it warns and will be removed in a future version).

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.enhancement.dehazing.<function>)`).

### Function notes

**`get_dark_channel`**: Each output pixel is the minimum of all three channels over a `patch_size` square
patch of the image padded with 255. As in the original, the patch lags one pixel
behind the output position (see below).

**`eal`**: The original splits the image into planes it calls R, G, B, but `cvSplit` writes
them in memory (BGR) order, so the result is in BGR order, matching the pixels it is
later combined with.

**`et`**: `t = (unsigned char)((1 - w * dark / max(A)) * 255)` computed in double.

**`ej`**: `J = (I - A) / max(t / 255, t_min) + A` per channel in double, rounded half to even
and saturated to [0, 255] (`cvSet2D` semantics).

**`run_dehazing_using_dark_channel_prior`**: Runs `get_dark_channel`, `eal`, `et` and `ej` in sequence.
The intermediate images the original only displays ("Dark Channel",
"Transmission") are available by calling those functions directly.

## Example

```python
import cv2
from dip_algo.enhancement.dehazing import run_dehazing_using_dark_channel_prior

image = cv2.imread("input.png")
result = run_dehazing_using_dark_channel_prior(image)
cv2.imwrite("result.png", result)
```

## Parameters

### `DehazingConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `PATCH_SIZE` | int | `3` | Side length of the square patch of the dark channel (from code). |
| `W` | float | `0.95` | Share of the haze that is removed, the factor `w` of the transmission estimate (constant in the function, from code). |
| `T_MIN` | float | `0.1` | Lower bound of the transmission, above 0 (constant in the function, from code). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `get_dark_channel` | `patch_size` | int | `3` | Patch side length (>= 1). |
| `et` | `w` | float | `0.95` | Share of the haze that is removed. |
| `ej` | `t_min` | float | `0.1` | Lower bound of the transmission, above 0. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* The patch position is updated at the END of the loop body, so pixel (i, j) uses the
  patch of the previously visited pixel: centered at (i, j-1) for j >= 1, at (i-1, W-1)
  for j == 0 and i >= 1, and at (0, 0) for the first pixel. The dark channel is therefore
  shifted one pixel to the right (and wraps at the row start).

## Differences and limits

It allocates its work images with the fixed size 720x480
(`VIDEO_WIDTH` x `VIDEO_HEIGHT`) and `cvSplit` asserts on any other size; it also
indexes `imageData` with `width` instead of `widthStep`, which is only correct when the
width is a multiple of 4. The port sizes its images from the input and indexes them by row
and column, so it accepts any size; for 720x480 input the result is the original's.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| DE_HAZING:1 | 1/1 | 446.412 | 10.228 | 0.02 | 895 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* Single Image Haze Removal Using Dark Channel Prior, CVPR 2009 (http://research.microsoft.com/en-us/um/people/jiansun/papers/dehaze_cvpr2009.pdf)

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

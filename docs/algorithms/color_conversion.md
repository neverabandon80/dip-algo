# Color conversion

`dip_algo.color.color_conversion` · [All algorithms](../../README.en.md#algorithms)

Converts a BGR image to single planes. Besides color spaces it contains extraction rules for red, yellow, green and blue regions.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `extract_y_channel_in_rgb` | Y channel with the integer approximation `(77R + 150G + 29B + 128) >> 8`. | - |
| `convert_rgb2yuv` | Integer YUV: Y as in `extract_y_channel_in_rgb`, U/V offset by 128. | COLOR_CONVERSION:2 |
| `split_rgb` | Return the (red, green, blue) planes. | COLOR_CONVERSION:7 |
| `extract_pure_rgby_using_rgby_filtering` | Pure red/green/blue/yellow filters of RGB differences. | COLOR_CONVERSION:11 |
| `convert_rgb2gray` | Gray = trunc(Limit(0.299 R + 0.587 G + 0.114 B)) computed in double. | COLOR_CONVERSION:1 |
| `convert_rgb2hsl` | HSL in [0, 255] computed in double. | COLOR_CONVERSION:4 |
| `convert_rgb2hsp` | HSP (hue, saturation, perceived brightness) in [0, 255]. | COLOR_CONVERSION:5 |
| `change_color_saturation` | Scale saturation around perceived brightness by `config.CHANGE_FACTOR`. | COLOR_CONVERSION:6 |
| `extract_red_color_in_rgb` | Red emphasis `(r - g) * 0.5 + 0.5` on normalized channels. | COLOR_CONVERSION:8 |
| `extract_rby_color_using_ruta` | Red/blue/yellow color maps of Ruta et al.. | COLOR_CONVERSION:9 |
| `convert_rgb2normalized_rgb` | Chromaticity r = R/(R+G+B) etc. scaled to [0, 255]. | COLOR_CONVERSION:10 |
| `extract_rgby_color_using_ruta` | Red/green/blue/yellow color maps of Ruta et al.. | COLOR_CONVERSION:12 |
| `extract_irgby_color_using_itti` | Intensity and broadly-tuned R/G/B/Y channels of Itti et al.. | COLOR_CONVERSION:13 |
| `extract_ry_color_using_basu` | Pure red and yellow maps of Basu et al.. | COLOR_CONVERSION:14 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.color.color_conversion.<function>)`).

### Function notes

**`extract_y_channel_in_rgb`**: This is also the conversion the original driver applies to every color frame before
running a gray-scale algorithm.

**`extract_rby_color_using_ruta`**: Pixels with R+G+B == 0 are left at 0 (the original skips them).

## Example

```python
import cv2
from dip_algo.color.color_conversion import convert_rgb2hsl, extract_y_channel_in_rgb

image = cv2.imread("input.png")  # BGR
gray = extract_y_channel_in_rgb(image)
h, s, l = convert_rgb2hsl(image)
cv2.imwrite("gray.png", gray)
```

## Parameters

### `ColorConversionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `CHANGE_FACTOR` | float | `1.5` | Saturation multiplier used by `change_color_saturation` (from code): 0 = gray, 1 = unchanged, 2 = doubled. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

All functions take a uint8 BGR image of shape (H, W, 3) and return uint8 planes of
shape (H, W). The original implementation is a set of hand-written per-pixel loops.
Integer-only conversions are vectorized with NumPy; floating-point ones are Numba loops
that keep the original operation order and precision (C `float` -> float32, `double`
-> float64). Every float32 constant is typed explicitly because Numba would otherwise
promote mixed float32/int or float32/literal arithmetic to float64.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| COLOR_CONVERSION:1 | 4/4 | 0.715 | 0.391 | 0.55 | 268 |
| COLOR_CONVERSION:2 | 4/4 | 0.992 | 1.219 | 1.23 | 2 |
| COLOR_CONVERSION:4 | 4/4 | 4.834 | 3.901 | 0.81 | 382 |
| COLOR_CONVERSION:5 | 4/4 | 4.928 | 4.130 | 0.84 | 383 |
| COLOR_CONVERSION:6 | 4/4 | 6.705 | 3.927 | 0.59 | 364 |
| COLOR_CONVERSION:7 | 4/4 | 0.577 | 0.313 | 0.54 | 0 |
| COLOR_CONVERSION:8 | 4/4 | 0.924 | 0.810 | 0.88 | 265 |
| COLOR_CONVERSION:9 | 4/4 | 2.497 | 1.725 | 0.69 | 380 |
| COLOR_CONVERSION:10 | 4/4 | 2.089 | 1.830 | 0.88 | 329 |
| COLOR_CONVERSION:11 | 4/4 | 2.072 | 1.508 | 0.73 | 2 |
| COLOR_CONVERSION:12 | 4/4 | 3.330 | 2.456 | 0.74 | 372 |
| COLOR_CONVERSION:13 | 4/4 | 3.533 | 2.687 | 0.76 | 325 |
| COLOR_CONVERSION:14 | 4/4 | 2.071 | 1.787 | 0.86 | 321 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `extract_irgby_color_using_itti`: "A model of saliency-based visual attention for rapid scene analysis"
* `extract_ry_color_using_basu`: "Night Time Vehicle Detection for Adaptive Beam and Collision Avoidance Systems"
* `convert_rgb2normalized_rgb`: "Traffic Light Detection with Color and Edge Information"

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

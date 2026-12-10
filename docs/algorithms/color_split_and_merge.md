# Color space planes

`dip_algo.color.color_split_and_merge` · [All algorithms](../../README.en.md#algorithms)

Every function takes a BGR image and returns the planes of one color space, scaled to 8 bits.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `convert_rgb_data_to_various_gray_scale` | Five gray-scale versions of a BGR image. | COLOR_SPLIT_AND_MERGE:1 |
| `convert_rgb_data_to_hsi_data` | HSI planes. | COLOR_SPLIT_AND_MERGE:2 |
| `convert_rgb_data_to_cmy_data` | C = 255 - R, M = 255 - G, Y = 255 - B. | COLOR_SPLIT_AND_MERGE:3 |
| `convert_rgb_data_to_cmyk_data` | CMYK planes with K = min(C, M, Y) and C - K, M - K, Y - K. | COLOR_SPLIT_AND_MERGE:4 |
| `convert_rgb_data_to_hsl_data` | H, S, L planes scaled to [0, 255] (`ConvertRGBDataToHSLData`, delta-based hue). | COLOR_SPLIT_AND_MERGE:5 |
| `convert_rgb_data_to_hls_data` | H, L, S planes scaled to [0, 255] (`ConvertRGBDataToHLSData`, sextant hue). | COLOR_SPLIT_AND_MERGE:6 |
| `convert_rgb_data_to_yiq_data` | Y, I + 128, Q + 128 planes, clamped and truncated. | COLOR_SPLIT_AND_MERGE:7 |
| `convert_rgb_data_to_yuv_data` | Y, U + 128, V + 128 planes, clamped and truncated. | COLOR_SPLIT_AND_MERGE:8 |
| `convert_rgb_data_to_xyz_data` | CIE X, Y, Z planes from 0-255 RGB, clamped and truncated. | COLOR_SPLIT_AND_MERGE:9 |
| `convert_rgb_data_to_ycbcr_data` | Y, Cb + 128, Cr + 128 planes, clamped and truncated. | COLOR_SPLIT_AND_MERGE:14 |
| `convert_rgb_data_to_lab_data` | L, A, B planes from the 0-255 XYZ of case 9. | COLOR_SPLIT_AND_MERGE:10 |
| `convert_rgb_data_to_luv_data1` | L, U, V planes (`ConvertRGBDataToLUVData1` with `RGBtoXYZ`/`XYZtoLUV`). | COLOR_SPLIT_AND_MERGE:11 |
| `convert_rgb_data_to_ycc_data` | Y, C1, C2 planes (`ConvertRGBDataToYCCData`, Intel IPP PhotoYCC coefficients), rounded; C2 uses red in place of green as in the original. | COLOR_SPLIT_AND_MERGE:12 |
| `convert_rgb_data_to_ycocg_data` | Y, Co, Cg planes from separately rounded terms; negative Co/Cg clamp to 0 (no offset is added). | COLOR_SPLIT_AND_MERGE:13 |
| `convert_rgb_data_to_l1l2l3_data` | Gevers-Smeulders l1l2l3 planes. | COLOR_SPLIT_AND_MERGE:15 |
| `convert_rgb_data_to_nr_ng_nb_data` | Normalized RGB planes R/S, G/S, B/S (S = R+G+B) times 255, rounded; `config.UNDEFINED_VAL_NRNGNB` for black pixels. | COLOR_SPLIT_AND_MERGE:16 |
| `convert_rgb_data_to_kender_hsi_data` | Kender's fast exact HSI. | COLOR_SPLIT_AND_MERGE:17 |
| `convert_rgb_data_to_i1i2i3_data` | Ohta I1 = (R+G+B)/3, I2 = (R-B)/2, I3 = (2G-R-B)/4, rounded and clamped to [0, 255] (`ConvertRGBDataToI1I2I3Data`; negative I2/I3 become 0). | COLOR_SPLIT_AND_MERGE:18 |
| `convert_rgb_data_to_sct_data` | Spherical coordinate transform. | COLOR_SPLIT_AND_MERGE:19 |
| `convert_rgb_data_to_rby_data` | Red, blue, yellow planes of Ruta et al.. | COLOR_SPLIT_AND_MERGE:20 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.color.color_split_and_merge.<function>)`).

### Function notes

**`convert_rgb_data_to_various_gray_scale`**: Returns, in order: `R*0.2999+G*0.587+B*0.114`, `(R+G+B)/3`, `G`,
`sqrt(R^2+G^2+B^2)/sqrt(3)` (sum and square root in C `float`) and
`R*0.212671+G*0.715160+B*0.071169`, each truncated to uint8.

**`convert_rgb_data_to_hsi_data`**: H = acos-based hue in degrees scaled to [0, 255] (0 when R = G = B), S = saturation
times 255 (0 for a black pixel, see module notes), I = (R+G+B)/3; all truncated.

**`convert_rgb_data_to_hls_data`**: Returned in the original argument order (H, L, S).

**`convert_rgb_data_to_lab_data`**: White point (0.98072, 1.0, 1.18225); values are clamped to [0, 255] and truncated
(negative A/B become 0, L saturates for most colors since XYZ is not normalized).

**`convert_rgb_data_to_luv_data1`**: RGB is normalized to [0, 1]; L*255/100, (U+134)*255/354 and (V+140)*255/256 are
clamped to [0, 255] and truncated.

**`convert_rgb_data_to_l1l2l3_data`**: l1 = (R-G)^2 / S, l2 = (R-B)^2 / S, l3 = (G-B)^2 / S with S the sum of the three
squares, times 255 and rounded; `config.UNDEFINED_VAL_L1L2L3` where R = G = B.

**`convert_rgb_data_to_kender_hsi_data`**: H in [0, 2*pi], S in [0, 1] and I in [0, 1] are each multiplied by 255, rounded
(`ROUND`) and clamped to [0, 255] (so hues above 1 radian saturate at 255).
Undefined components (hue when R = G = B, saturation when R = G = B = 0) are
`config.UNDEFINED_VAL_KENDERHSI`.

**`convert_rgb_data_to_sct_data`**: L = |(R, G, B)| rounded, angle A = acos(B / L) and angle B = atan2(G, R) times 255,
rounded; all clamped to [0, 255]. For R = G = 0: L = B, angle A = 0 (or
`Limit(ROUND(config.UNDEFINED_VAL_SCT))` when B = 0 too), angle B = 0.

**`convert_rgb_data_to_rby_data`**: E.g. red = max(0, min(R - G, R - B)) / (R + G + B) in C `float`, times 255 plus
0.5, truncated; black pixels stay 0.

## Example

```python
import cv2
from dip_algo.color.color_split_and_merge import convert_rgb_data_to_lab_data

image = cv2.imread("input.png")  # BGR
l, a, b = convert_rgb_data_to_lab_data(image)
cv2.imwrite("l.png", l)
```

## Parameters

### `ColorSplitAndMergeConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `UNDEFINED_VAL_L1L2L3` | float | `0.0` | Output value of all three L1L2L3 components when R = G = B (header comment: "The value that represents an undefined output. The output values are undefined when R = G = B."). Stored as the original `(unsigned char)` of a double: -1 < value < 256, else `ValueError`. |
| `UNDEFINED_VAL_NRNGNB` | float | `0.0` | Output value of all three normalized RGB components when R + G + B = 0 (header comment: "The value that represents an undefined output. The output values are undefined when R = G = B." -- the code tests R + G + B == 0). Same range rule as above. |
| `UNDEFINED_VAL_KENDERHSI` | float | `0.0` | Output value of undefined Kender HSI components: the hue when R = G = B and the saturation when R = G = B = 0 (header comment: ColorSplitAndMerge.h names it the parameter of ConvertRGBDataToKenderHSIData and states when hue/saturation are undefined). Stored like the original `(unsigned char)` of a double, so it must satisfy -1 < value < 256 (otherwise the conversion is undefined behavior in C -> `ValueError`). |
| `UNDEFINED_VAL_SCT` | float | `0.0` | Value of the second SCT component (angle A) when R = G = B = 0 (header comment: "undefined The value that represents an undefined output"); written as `Limit(ROUND(value))`, i.e. rounded and clamped to [0, 255]. The third component is 0 regardless (from code). Must be finite with \|value\| < 2**31 - 1 (`int` conversion), else `ValueError`. |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

Common C semantics reproduced: `Limit()` (clamp to [0, 255] in the operand's type)
followed by the `(unsigned char)` conversion (truncation toward zero); `ROUND(X)`
(`NoiseRemovalConfig.h`: `X < 0.0 ? X - 0.5 : X + 0.5` in double) assigned to
`int` (truncation). The `(unsigned char)` conversion of a NaN is undefined behavior
in C; the reference build (GCC, x86-64, `cvttsd2si`) yields 0 and so does the port.

* Kender HSI, "min = RED" branch: `PI` there is `3.14f` (`HOGFeatureConfig.h`
  redefines `PI` after `NoiseRemovalConfig.h`; the last definition wins in this
  translation unit), so the hue is offset by `(double)3.14f - pi`.
* YCC: `nC2` uses the red value twice (`nr * 0.373 + nr * -0.312`; green unused).
* HSI: the black pixel's saturation is `0 * inf = NaN` -> 0; the hue factor is
  `57.2957951` (`PI_FOR_COLOR` is not used).
* XYZ/LAB use `Y = ... + 0.144 * b` (not 0.114) and `Z = ... + 1.117 * b` while
  LUV1's `RGBtoXYZ` uses `X = ... + 0.2000 * b` and `Z = ... + 1.1120 * b`.
* RBY: pixels with `R + G + B == 0` are skipped (`continue`) and keep the
  zero-initialized destination (0 here).
* HLS: an undefined hue is `-1` before scaling and therefore clamps to 0.
* I1I2I3: I2 and I3 (in [-127.5, 127.5]) get no offset, so their negative half is 0.
* SCT: for R = G = 0 the third component is always 0 (`UNDEFINED_VAL_SCT` is applied
  only to the second one, through `Limit(ROUND(value))`); the angles (in [0, pi/2])
  are multiplied by 255, so angles above 1 radian saturate at 255.

## Differences and limits

* Outputs are returned instead of written into caller buffers, and the intermediate
  `colorRawData` copy of the input (`ConvertIplImageToRGBData`) is not returned (it
  is the input itself; the driver never displays it).
* No size limit: the class has no work buffers of its own (the driver's 720x480 output
  buffers are caller-side), so any (H, W) including 0x0 is accepted.

## Implementation

The integer-only conversions (CMY, CMYK) are NumPy; every floating-point
conversion is a Numba kernel that mirrors the C loop body, operation order and precision
(C `double` -> float64, `float` -> float32; no fastmath). `acos`/`atan2`/`pow`/
`sqrt` are the libm functions, as in the original. `pow(x, 2.0)` and
`pow((float)x, (float)2)` of the original are written `x * x` (GCC folds them to the
square; exact for these integer operands). Kernels that may divide by zero use
`error_model="numpy"` (IEEE division as in C). No OpenCV call exists in the original,
so no cv2 is used.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| COLOR_SPLIT_AND_MERGE:1 | 4/4 | 2.460 | 1.676 | 0.68 | 270 |
| COLOR_SPLIT_AND_MERGE:2 | 4/4 | 10.020 | 9.610 | 0.96 | 364 |
| COLOR_SPLIT_AND_MERGE:3 | 4/4 | 1.052 | 0.535 | 0.51 | 1 |
| COLOR_SPLIT_AND_MERGE:4 | 4/4 | 1.436 | 0.593 | 0.41 | 1 |
| COLOR_SPLIT_AND_MERGE:5 | 4/4 | 6.190 | 5.062 | 0.82 | 338 |
| COLOR_SPLIT_AND_MERGE:6 | 4/4 | 5.059 | 4.197 | 0.83 | 317 |
| COLOR_SPLIT_AND_MERGE:7 | 4/4 | 2.003 | 1.277 | 0.64 | 315 |
| COLOR_SPLIT_AND_MERGE:8 | 4/4 | 1.972 | 1.290 | 0.65 | 318 |
| COLOR_SPLIT_AND_MERGE:9 | 4/4 | 1.903 | 1.460 | 0.77 | 310 |
| COLOR_SPLIT_AND_MERGE:10 | 4/4 | 18.202 | 18.603 | 1.02 | 373 |
| COLOR_SPLIT_AND_MERGE:11 | 4/4 | 12.415 | 12.399 | 1.00 | 395 |
| COLOR_SPLIT_AND_MERGE:12 | 4/4 | 2.749 | 2.144 | 0.78 | 308 |
| COLOR_SPLIT_AND_MERGE:13 | 4/4 | 2.080 | 1.235 | 0.59 | 344 |
| COLOR_SPLIT_AND_MERGE:14 | 4/4 | 1.971 | 1.339 | 0.68 | 320 |
| COLOR_SPLIT_AND_MERGE:15 | 4/4 | 2.778 | 1.720 | 0.62 | 299 |
| COLOR_SPLIT_AND_MERGE:16 | 4/4 | 2.463 | 1.517 | 0.62 | 280 |
| COLOR_SPLIT_AND_MERGE:17 | 4/4 | 8.038 | 7.462 | 0.93 | 375 |
| COLOR_SPLIT_AND_MERGE:18 | 4/4 | 2.555 | 1.185 | 0.46 | 303 |
| COLOR_SPLIT_AND_MERGE:19 | 4/4 | 11.439 | 10.520 | 0.92 | 322 |
| COLOR_SPLIT_AND_MERGE:20 | 4/4 | 2.700 | 2.081 | 0.77 | 322 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* `convert_rgb_data_to_l1l2l3_data`: Gevers T. and Smeulders A.W.M. (1999) "Color Based Object Recognition" Pattern Recognition, 32(3): 453-463
* `convert_rgb_data_to_nr_ng_nb_data`: Gevers T. (2001) "Color in Image Search Engines" in Principles of Visual Information Retrieval, M.S. Lew (Editor), Springer-Verlag
* `convert_rgb_data_to_kender_hsi_data`: Kender J.R. (1976) "Saturation, Hue, and Normalized Color: Calculation, Digitization Effects, and Use" Carnegie-Mellon University Computer Science
* `convert_rgb_data_to_kender_hsi_data`: Kender J.R. (1977) "Instabilities in Color Transformations" Proc. of the 1st  IEEE Computer Society Conf. on Pattern Recognition and Image Processing, pp. 266-274
* `convert_rgb_data_to_kender_hsi_data`: Palus, H.; Bereska, D. (1995) "The Comparison Between Transformations from RGB Colour Space to IHS Colour Space, Used for Object Recognition" Proc. of the 5th Int. Conf. on Image Processing and its Applications, pp. 825-827
* `convert_rgb_data_to_i1i2i3_data`: Ohta Y., Kanade T., and Sakai T. (1980) "Color Information for Region Segmentation"  Computer Graphics and Image Processing, 13(3): 222-241
* `convert_rgb_data_to_sct_data`: Umbaugh S.E., Moss R.H., and Stoecker W.V. (1989) "Automatic Color Segmentation of Images with Application to Detection of Variegated Coloring in Skin Tumors" IEEE Engineering in Medicine and Biology Magazine, 8(4): 43-52
* `convert_rgb_data_to_sct_data`: Umbaugh S.E. (2005) "Computer Imaging: Digital Image Analysis and Processing" CRC Press
* `convert_rgb_data_to_sct_data`: Minten B.W., Murphy R.R., Hyams J., and Micire M. (2001) "Low-Order-Complexity Vision-Based Docking" IEEE Trans. on Robotics and Automation, 17(6): 922-930

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).

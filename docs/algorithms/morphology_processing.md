# Morphology

`dip_algo.morphology.morphology_processing` · [All algorithms](../../README.en.md#algorithms)

Gray morphology with a 3x3 window, binary morphology with twelve fixed structuring elements, and top-hat transforms. The binary functions expect an image of 0 and 255.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_gray_dilation` | Gray dilation: 3x3 maximum over the window inside the image. | MORPHOLOGY_PROCESSING:1 |
| `run_gray_erosion` | Gray erosion: 3x3 minimum over the window inside the image. | MORPHOLOGY_PROCESSING:2 |
| `run_gray_closing` | Gray closing: `run_gray_dilation` then `run_gray_erosion`. | MORPHOLOGY_PROCESSING:3 |
| `run_gray_opening` | Gray opening: `run_gray_erosion` then `run_gray_dilation`. | MORPHOLOGY_PROCESSING:4 |
| `run_black_top_hat_transform` | Black top hat of a binary image: `SAT_UCHAR(closing - src)`. | MORPHOLOGY_PROCESSING:5 |
| `run_white_top_hat_transform` | White top hat of a binary image: `SAT_UCHAR(src - opening)`. | MORPHOLOGY_PROCESSING:6 |
| `run_binary_dilation_3by3_rect_se` | Binary dilation with the 3by3 rect structuring element [111], [111], [111]. | MORPHOLOGY_PROCESSING:7 |
| `run_binary_erosion_3by3_rect_se` | Binary erosion with the 3by3 rect structuring element [111], [111], [111]. | MORPHOLOGY_PROCESSING:8 |
| `run_binary_closing_3by3_rect_se` | Binary closing with the 3by3 rect structuring element [111], [111], [111]. | MORPHOLOGY_PROCESSING:9 |
| `run_binary_opening_3by3_rect_se` | Binary opening with the 3by3 rect structuring element [111], [111], [111]. | MORPHOLOGY_PROCESSING:10 |
| `run_binary_dilation_5by5_rect_se` | Binary dilation with the 5by5 rect structuring element [11111], [11111], [11111], [11111], [11111]. | MORPHOLOGY_PROCESSING:11 |
| `run_binary_erosion_5by5_rect_se` | Binary erosion with the 5by5 rect structuring element [11111], [11111], [11111], [11111], [11111]. | MORPHOLOGY_PROCESSING:12 |
| `run_binary_closing_5by5_rect_se` | Binary closing with the 5by5 rect structuring element [11111], [11111], [11111], [11111], [11111]. | MORPHOLOGY_PROCESSING:13 |
| `run_binary_opening_5by5_rect_se` | Binary opening with the 5by5 rect structuring element [11111], [11111], [11111], [11111], [11111]. | MORPHOLOGY_PROCESSING:14 |
| `run_binary_dilation_3by3_cross_se` | Binary dilation with the 3by3 cross structuring element [010], [111], [010]. | MORPHOLOGY_PROCESSING:15 |
| `run_binary_erosion_3by3_cross_se` | Binary erosion with the 3by3 cross structuring element [010], [111], [010]. | MORPHOLOGY_PROCESSING:16 |
| `run_binary_closing_3by3_cross_se` | Binary closing with the 3by3 cross structuring element [010], [111], [010]. | MORPHOLOGY_PROCESSING:17 |
| `run_binary_opening_3by3_cross_se` | Binary opening with the 3by3 cross structuring element [010], [111], [010]. | MORPHOLOGY_PROCESSING:18 |
| `run_binary_dilation_5by5_cross_se` | Binary dilation with the 5by5 cross structuring element [00100], [00100], [11111], [00100], [00100]. | MORPHOLOGY_PROCESSING:19 |
| `run_binary_erosion_5by5_cross_se` | Binary erosion with the 5by5 cross structuring element [00100], [00100], [11111], [00100], [00100]. | MORPHOLOGY_PROCESSING:20 |
| `run_binary_closing_5by5_cross_se` | Binary closing with the 5by5 cross structuring element [00100], [00100], [11111], [00100], [00100]. | MORPHOLOGY_PROCESSING:21 |
| `run_binary_opening_5by5_cross_se` | Binary opening with the 5by5 cross structuring element [00100], [00100], [11111], [00100], [00100]. | MORPHOLOGY_PROCESSING:22 |
| `run_binary_dilation_3by3_xshape_se` | Binary dilation with the 3by3 xshape structuring element [101], [010], [101]. | MORPHOLOGY_PROCESSING:23 |
| `run_binary_erosion_3by3_xshape_se` | Binary erosion with the 3by3 xshape structuring element [101], [010], [101]. | MORPHOLOGY_PROCESSING:24 |
| `run_binary_closing_3by3_xshape_se` | Binary closing with the 3by3 xshape structuring element [101], [010], [101]. | MORPHOLOGY_PROCESSING:25 |
| `run_binary_opening_3by3_xshape_se` | Binary opening with the 3by3 xshape structuring element [101], [010], [101]. | MORPHOLOGY_PROCESSING:26 |
| `run_binary_dilation_5by5_xshape_se` | Binary dilation with the 5by5 xshape structuring element [10001], [01010], [00100], [01010], [10001]. | MORPHOLOGY_PROCESSING:27 |
| `run_binary_erosion_5by5_xshape_se` | Binary erosion with the 5by5 xshape structuring element [10001], [01010], [00100], [01010], [10001]. | MORPHOLOGY_PROCESSING:28 |
| `run_binary_closing_5by5_xshape_se` | Binary closing with the 5by5 xshape structuring element [10001], [01010], [00100], [01010], [10001]. | MORPHOLOGY_PROCESSING:29 |
| `run_binary_opening_5by5_xshape_se` | Binary opening with the 5by5 xshape structuring element [10001], [01010], [00100], [01010], [10001]. | MORPHOLOGY_PROCESSING:30 |
| `run_binary_dilation_5by5_circle_se` | Binary dilation with the 5by5 circle structuring element [01110], [11111], [11111], [11111], [01110]. | MORPHOLOGY_PROCESSING:31 |
| `run_binary_erosion_5by5_circle_se` | Binary erosion with the 5by5 circle structuring element [01110], [11111], [11111], [11111], [01110]. | MORPHOLOGY_PROCESSING:32 |
| `run_binary_closing_5by5_circle_se` | Binary closing with the 5by5 circle structuring element [01110], [11111], [11111], [11111], [01110]. | MORPHOLOGY_PROCESSING:33 |
| `run_binary_opening_5by5_circle_se` | Binary opening with the 5by5 circle structuring element [01110], [11111], [11111], [11111], [01110]. | MORPHOLOGY_PROCESSING:34 |
| `run_binary_dilation_5by5_diamond_se` | Binary dilation with the 5by5 diamond structuring element [00100], [01110], [11111], [01110], [00100]. | MORPHOLOGY_PROCESSING:35 |
| `run_binary_erosion_5by5_diamond_se` | Binary erosion with the 5by5 diamond structuring element [00100], [01110], [11111], [01110], [00100]. | MORPHOLOGY_PROCESSING:36 |
| `run_binary_closing_5by5_diamond_se` | Binary closing with the 5by5 diamond structuring element [00100], [01110], [11111], [01110], [00100]. | MORPHOLOGY_PROCESSING:37 |
| `run_binary_opening_5by5_diamond_se` | Binary opening with the 5by5 diamond structuring element [00100], [01110], [11111], [01110], [00100]. | MORPHOLOGY_PROCESSING:38 |
| `run_binary_dilation_3by1_horizontal_se` | Binary dilation with the 3by1 horizontal structuring element [111]. | MORPHOLOGY_PROCESSING:39 |
| `run_binary_erosion_3by1_horizontal_se` | Binary erosion with the 3by1 horizontal structuring element [111]. | MORPHOLOGY_PROCESSING:40 |
| `run_binary_closing_3by1_horizontal_se` | Binary closing with the 3by1 horizontal structuring element [111]. | MORPHOLOGY_PROCESSING:41 |
| `run_binary_opening_3by1_horizontal_se` | Binary opening with the 3by1 horizontal structuring element [111]. | MORPHOLOGY_PROCESSING:42 |
| `run_binary_dilation_5by1_horizontal_se` | Binary dilation with the 5by1 horizontal structuring element [11111]. | MORPHOLOGY_PROCESSING:43 |
| `run_binary_erosion_5by1_horizontal_se` | Binary erosion with the 5by1 horizontal structuring element [11111]. | MORPHOLOGY_PROCESSING:44 |
| `run_binary_closing_5by1_horizontal_se` | Binary closing with the 5by1 horizontal structuring element [11111]. | MORPHOLOGY_PROCESSING:45 |
| `run_binary_opening_5by1_horizontal_se` | Binary opening with the 5by1 horizontal structuring element [11111]. | MORPHOLOGY_PROCESSING:46 |
| `run_binary_dilation_1by3_vertical_se` | Binary dilation with the 1by3 vertical structuring element [1], [1], [1]. | MORPHOLOGY_PROCESSING:47 |
| `run_binary_erosion_1by3_vertical_se` | Binary erosion with the 1by3 vertical structuring element [1], [1], [1]. | MORPHOLOGY_PROCESSING:48 |
| `run_binary_closing_1by3_vertical_se` | Binary closing with the 1by3 vertical structuring element [1], [1], [1]. | MORPHOLOGY_PROCESSING:49 |
| `run_binary_opening_1by3_vertical_se` | Binary opening with the 1by3 vertical structuring element [1], [1], [1]. | MORPHOLOGY_PROCESSING:50 |
| `run_binary_dilation_1by5_vertical_se` | Binary dilation with the 1by5 vertical structuring element [1], [1], [1], [1], [1]. | MORPHOLOGY_PROCESSING:51 |
| `run_binary_erosion_1by5_vertical_se` | Binary erosion with the 1by5 vertical structuring element [1], [1], [1], [1], [1]. | MORPHOLOGY_PROCESSING:52 |
| `run_binary_closing_1by5_vertical_se` | Binary closing with the 1by5 vertical structuring element [1], [1], [1], [1], [1]. | MORPHOLOGY_PROCESSING:53 |
| `run_binary_opening_1by5_vertical_se` | Binary opening with the 1by5 vertical structuring element [1], [1], [1], [1], [1]. | MORPHOLOGY_PROCESSING:54 |
| `run_white_top_hat_transform_using_gray` | Gray white top hat: `SAT_UCHAR(image - opening)`. | MORPHOLOGY_PROCESSING:57 |
| `run_black_top_hat_transform_using_gray` | Gray black top hat: `SAT_UCHAR(closing - image)`. | MORPHOLOGY_PROCESSING:58 |
| `run_white_top_hat_transform_using_binary` | Binary white top hat: `SAT_UCHAR(image - opening)`. | MORPHOLOGY_PROCESSING:59 |
| `run_black_top_hat_transform_using_binary` | Binary black top hat: `SAT_UCHAR(closing - image)`. | MORPHOLOGY_PROCESSING:60 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.morphology.morphology_processing.<function>)`).

### Function notes

**`run_black_top_hat_transform`**: The closing is the original's `RunClosing` (3x3 window counts, with its border test and
row wrap-around, see the module docstring). Meant for 0/255 images.

**`run_white_top_hat_transform`**: The opening is the original's `RunOpening` (3x3 window counts, with its border test
and row wrap-around, see the module docstring). Meant for 0/255 images.

**`run_binary_dilation_3by3_rect_se`, `run_binary_dilation_3by3_cross_se`, `run_binary_dilation_3by3_xshape_se`, `run_binary_dilation_3by1_horizontal_se`, `run_binary_dilation_1by3_vertical_se`**: A 0 pixel becomes 255 if any SE pixel is nonzero; only pixels at least 1 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_erosion_3by3_rect_se`, `run_binary_erosion_3by3_cross_se`, `run_binary_erosion_3by3_xshape_se`, `run_binary_erosion_3by1_horizontal_se`, `run_binary_erosion_1by3_vertical_se`**: A nonzero pixel becomes 0 if any SE pixel is 0; only pixels at least 1 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_closing_3by3_rect_se`, `run_binary_closing_3by3_cross_se`, `run_binary_closing_3by3_xshape_se`, `run_binary_closing_3by1_horizontal_se`, `run_binary_closing_1by3_vertical_se`**: Dilation, then erosion of the result; only pixels at least 1 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_opening_3by3_rect_se`, `run_binary_opening_3by3_cross_se`, `run_binary_opening_3by3_xshape_se`, `run_binary_opening_3by1_horizontal_se`, `run_binary_opening_1by3_vertical_se`**: Erosion, then dilation of the result; only pixels at least 1 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_dilation_5by5_rect_se`, `run_binary_dilation_5by5_cross_se`, `run_binary_dilation_5by5_xshape_se`, `run_binary_dilation_5by5_circle_se`, `run_binary_dilation_5by5_diamond_se`, `run_binary_dilation_5by1_horizontal_se`, `run_binary_dilation_1by5_vertical_se`**: A 0 pixel becomes 255 if any SE pixel is nonzero; only pixels at least 2 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_erosion_5by5_rect_se`, `run_binary_erosion_5by5_cross_se`, `run_binary_erosion_5by5_xshape_se`, `run_binary_erosion_5by5_circle_se`, `run_binary_erosion_5by5_diamond_se`, `run_binary_erosion_5by1_horizontal_se`, `run_binary_erosion_1by5_vertical_se`**: A nonzero pixel becomes 0 if any SE pixel is 0; only pixels at least 2 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_closing_5by5_rect_se`, `run_binary_closing_5by5_cross_se`, `run_binary_closing_5by5_xshape_se`, `run_binary_closing_5by5_circle_se`, `run_binary_closing_5by5_diamond_se`, `run_binary_closing_5by1_horizontal_se`, `run_binary_closing_1by5_vertical_se`**: Dilation, then erosion of the result; only pixels at least 2 pixel(s) from
every image border are processed, the others are copied.

**`run_binary_opening_5by5_rect_se`, `run_binary_opening_5by5_cross_se`, `run_binary_opening_5by5_xshape_se`, `run_binary_opening_5by5_circle_se`, `run_binary_opening_5by5_diamond_se`, `run_binary_opening_5by1_horizontal_se`, `run_binary_opening_1by5_vertical_se`**: Erosion, then dilation of the result; only pixels at least 2 pixel(s) from
every image border are processed, the others are copied.

**`run_white_top_hat_transform_using_gray`**: The opening is `MakeOpeningImage`: minimum then maximum over a square window of side
`2 * method + 3` clipped to the image.

**`run_black_top_hat_transform_using_gray`**: The closing is `MakeClosingImage`: maximum then minimum over a square window of side
`2 * method + 3` clipped to the image.

**`run_white_top_hat_transform_using_binary`**: The opening is `MakeOpeningBinaryImage`: binary erosion then dilation with a square SE
of side `2 * method + 3` (pixels within `method + 1` of the border are copied).

**`run_black_top_hat_transform_using_binary`**: The closing is `MakeClosingBinaryImage`: binary dilation then erosion with a square SE
of side `2 * method + 3` (pixels within `method + 1` of the border are copied).

## Example

```python
import cv2
from dip_algo.segmentation.image_binarization import run_fixed_thresholding
from dip_algo.morphology.morphology_processing import run_binary_opening_5by5_circle_se, run_gray_dilation

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
cv2.imwrite("dilated.png", run_gray_dilation(image))
binary = run_fixed_thresholding(image, 127)
cv2.imwrite("opened.png", run_binary_opening_5by5_circle_se(binary))
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_white_top_hat_transform_using_gray` | `method` | one of [0, 1, 2, 3, 4] | `1` | Square kernel size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The default 1 is the driver value. |
| `run_white_top_hat_transform_using_gray` | `return_opened` | bool | `False` | Also return the opening (the original's `Gray_Opened_Video` window). |
| `run_black_top_hat_transform_using_gray` | `method` | one of [0, 1, 2, 3, 4] | `1` | Square kernel size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The default 1 is the driver value. |
| `run_black_top_hat_transform_using_gray` | `return_closed` | bool | `False` | Also return the closing (the original's `Gray_Closed_Video` window). |
| `run_white_top_hat_transform_using_binary` | `method` | one of [0, 1, 2, 3, 4] | `1` | Square SE size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The default 1 is the driver value. |
| `run_white_top_hat_transform_using_binary` | `return_opened` | bool | `False` | Also return the opening (the original's `Binary_Opened_Video` window). |
| `run_black_top_hat_transform_using_binary` | `method` | one of [0, 1, 2, 3, 4] | `4` | Square SE size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The default 4 is the driver value. |
| `run_black_top_hat_transform_using_binary` | `return_closed` | bool | `False` | Also return the closing (the original's `Binary_Closed_Video` window). |

## Details

The two remaining driver cases of this algorithm type are not part of this package
(licensing reasons; see the project documentation).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Binary SE functions: pixels within the SE radius of the border (1 or 2 pixels, on all
  four sides even for the 1-D SEs) are copied unchanged; images smaller than the SE are
  returned unchanged. Non-binary values are kept unless the rule above changes them.
* `RunClosing`/`RunOpening` (cases 5-6) treat a pixel as border if
  `i == 0 || i == H - 1 || j == 0 || i == W - 1` with the row index `i` in the last
  test (the column test `j == W - 1` is missing): border pixels are copied, so in tall
  images the row `i == W - 1` is copied, and the last column is NOT a border column. For
  `j = W - 1` the 3x3 window reads `(i + n, W)`, which in the flat buffer is pixel
  `(i + n + 1, 0)` of the next row; for `(H - 2, W - 1)` that is index `W * H`, one
  byte past the image. The original reads heap memory there (source image) and in the
  zero-initialized `mTempBuf` member (second pass); this port uses 0 for both.
* Gray dilation/erosion use only the window pixels inside the image (no border value; the
  identity padding above gives the same result).

## Differences and limits

* Inputs are never modified. `RunBlackTopHatTransform`/`RunWhiteTopHatTransform`
  overwrite their source image with the closing/opening result (the driver passes a copy);
  here the source is left unchanged and only the top-hat image is returned.
* Intermediate images that the original only shows in a window (`Gray_Opened_Video`,
  `Gray_Closed_Video`, `Binary_Opened_Video`, `Binary_Closed_Video`) are returned on
  request (`return_opened` / `return_closed`).
* `RunBlackTopHatTransform`/`RunWhiteTopHatTransform` read one byte past the end of the
  image (see below); that byte is defined as 0 here.
* `method` outside `0..4` raises `ValueError` (the original asserts).
* `W * H > 720 * 480` raises `ValueError` in `run_black_top_hat_transform` and
  `run_white_top_hat_transform`: the original's member work buffers `mTempBuf` and
  `mCopySrcImage` hold `720 * 480` bytes and would overflow. The other functions use
  per-call buffers and accept any size.

## Implementation

The original calls no OpenCV function, so no cv2 is used. Dilation, erosion
and the top-hat differences are NumPy-vectorized with exactly the original's meaning
(only order-independent max/min/"any" reductions and uint8 comparisons):

* Gray max/min over the window clipped to the image = max/min over the image padded with
  0 (max) or 255 (min), computed separably (rows, then columns); the pad value can never
  win against the always-present center pixel.
* Binary SE dilation/erosion: the original tests "any SE pixel nonzero" (or zero) with a
  short-circuit `||` chain; here the same SE pixels are OR-ed as shifted boolean images
  (along each SE row, then over the SE rows). The 48 SE functions share this kernel; their
  SE masks and loop bounds were extracted mechanically from the original source (each
  3-pixel SE uses a 1-pixel border on all four sides, each 5-pixel SE a 2-pixel border, also
  for the 1-D horizontal/vertical SEs). The square-SE top hats (`MakeErosionBinaryImage`
  etc.) use it with square masks.
* `RunClosing`/`RunOpening` (cases 5-6, with their border test and row wrap-around) are
  Numba kernels transcribing the C loops on the flat buffer.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| MORPHOLOGY_PROCESSING:1 | 5/5 | 3.001 | 0.098 | 0.03 | 0 |
| MORPHOLOGY_PROCESSING:2 | 5/5 | 2.621 | 0.104 | 0.04 | 0 |
| MORPHOLOGY_PROCESSING:3 | 5/5 | 5.586 | 0.206 | 0.04 | 0 |
| MORPHOLOGY_PROCESSING:4 | 5/5 | 5.329 | 0.197 | 0.04 | 0 |
| MORPHOLOGY_PROCESSING:5 | 5/5 | 4.388 | 4.196 | 0.96 | 947 |
| MORPHOLOGY_PROCESSING:6 | 5/5 | 4.586 | 4.020 | 0.88 | 969 |
| MORPHOLOGY_PROCESSING:7 | 5/5 | 0.797 | 0.472 | 0.59 | 1 |
| MORPHOLOGY_PROCESSING:8 | 5/5 | 0.849 | 0.469 | 0.55 | 1 |
| MORPHOLOGY_PROCESSING:9 | 5/5 | 1.410 | 0.835 | 0.59 | 1 |
| MORPHOLOGY_PROCESSING:10 | 5/5 | 1.446 | 0.845 | 0.58 | 1 |
| MORPHOLOGY_PROCESSING:11 | 5/5 | 1.380 | 0.498 | 0.36 | 1 |
| MORPHOLOGY_PROCESSING:12 | 5/5 | 1.515 | 0.533 | 0.35 | 1 |
| MORPHOLOGY_PROCESSING:13 | 5/5 | 2.861 | 0.887 | 0.31 | 1 |
| MORPHOLOGY_PROCESSING:14 | 5/5 | 2.876 | 0.936 | 0.33 | 1 |
| MORPHOLOGY_PROCESSING:15 | 5/5 | 0.824 | 0.474 | 0.58 | 1 |
| MORPHOLOGY_PROCESSING:16 | 5/5 | 0.663 | 0.485 | 0.73 | 1 |
| MORPHOLOGY_PROCESSING:17 | 5/5 | 1.217 | 0.875 | 0.72 | 1 |
| MORPHOLOGY_PROCESSING:18 | 5/5 | 1.295 | 0.886 | 0.68 | 1 |
| MORPHOLOGY_PROCESSING:19 | 5/5 | 0.810 | 0.537 | 0.66 | 1 |
| MORPHOLOGY_PROCESSING:20 | 5/5 | 0.917 | 0.568 | 0.62 | 1 |
| MORPHOLOGY_PROCESSING:21 | 5/5 | 1.442 | 0.951 | 0.66 | 1 |
| MORPHOLOGY_PROCESSING:22 | 5/5 | 1.446 | 1.030 | 0.71 | 1 |
| MORPHOLOGY_PROCESSING:23 | 5/5 | 0.649 | 0.446 | 0.69 | 1 |
| MORPHOLOGY_PROCESSING:24 | 5/5 | 0.701 | 0.477 | 0.68 | 1 |
| MORPHOLOGY_PROCESSING:25 | 5/5 | 1.083 | 0.783 | 0.72 | 1 |
| MORPHOLOGY_PROCESSING:26 | 5/5 | 1.121 | 0.840 | 0.75 | 1 |
| MORPHOLOGY_PROCESSING:27 | 5/5 | 0.845 | 0.526 | 0.62 | 1 |
| MORPHOLOGY_PROCESSING:28 | 5/5 | 0.922 | 0.567 | 0.61 | 1 |
| MORPHOLOGY_PROCESSING:29 | 5/5 | 1.560 | 0.978 | 0.63 | 1 |
| MORPHOLOGY_PROCESSING:30 | 5/5 | 1.689 | 0.974 | 0.58 | 1 |
| MORPHOLOGY_PROCESSING:31 | 5/5 | 1.078 | 0.556 | 0.52 | 1 |
| MORPHOLOGY_PROCESSING:32 | 5/5 | 1.359 | 0.580 | 0.43 | 1 |
| MORPHOLOGY_PROCESSING:33 | 5/5 | 2.313 | 1.049 | 0.45 | 1 |
| MORPHOLOGY_PROCESSING:34 | 5/5 | 2.334 | 1.050 | 0.45 | 1 |
| MORPHOLOGY_PROCESSING:35 | 5/5 | 0.870 | 0.606 | 0.70 | 1 |
| MORPHOLOGY_PROCESSING:36 | 5/5 | 0.982 | 0.631 | 0.64 | 1 |
| MORPHOLOGY_PROCESSING:37 | 5/5 | 1.603 | 1.106 | 0.69 | 1 |
| MORPHOLOGY_PROCESSING:38 | 5/5 | 1.664 | 1.140 | 0.68 | 1 |
| MORPHOLOGY_PROCESSING:39 | 5/5 | 0.543 | 0.399 | 0.74 | 0 |
| MORPHOLOGY_PROCESSING:40 | 5/5 | 0.559 | 0.395 | 0.71 | 0 |
| MORPHOLOGY_PROCESSING:41 | 5/5 | 0.867 | 0.687 | 0.79 | 1 |
| MORPHOLOGY_PROCESSING:42 | 5/5 | 1.026 | 0.696 | 0.68 | 1 |
| MORPHOLOGY_PROCESSING:43 | 5/5 | 0.606 | 0.448 | 0.74 | 1 |
| MORPHOLOGY_PROCESSING:44 | 5/5 | 0.636 | 0.452 | 0.71 | 1 |
| MORPHOLOGY_PROCESSING:45 | 5/5 | 1.006 | 0.744 | 0.74 | 1 |
| MORPHOLOGY_PROCESSING:46 | 5/5 | 1.014 | 0.759 | 0.75 | 1 |
| MORPHOLOGY_PROCESSING:47 | 5/5 | 0.602 | 0.393 | 0.65 | 1 |
| MORPHOLOGY_PROCESSING:48 | 5/5 | 0.668 | 0.398 | 0.60 | 1 |
| MORPHOLOGY_PROCESSING:49 | 5/5 | 0.941 | 0.701 | 0.74 | 1 |
| MORPHOLOGY_PROCESSING:50 | 5/5 | 1.062 | 0.698 | 0.66 | 1 |
| MORPHOLOGY_PROCESSING:51 | 5/5 | 0.662 | 0.451 | 0.68 | 1 |
| MORPHOLOGY_PROCESSING:52 | 5/5 | 0.706 | 0.439 | 0.62 | 1 |
| MORPHOLOGY_PROCESSING:53 | 5/5 | 1.092 | 0.776 | 0.71 | 1 |
| MORPHOLOGY_PROCESSING:54 | 5/5 | 1.160 | 0.763 | 0.66 | 1 |
| MORPHOLOGY_PROCESSING:57 | 5/5 | 19.064 | 0.808 | 0.04 | 1 |
| MORPHOLOGY_PROCESSING:58 | 5/5 | 20.522 | 0.776 | 0.04 | 1 |
| MORPHOLOGY_PROCESSING:59 | 5/5 | 3.273 | 1.044 | 0.32 | 1 |
| MORPHOLOGY_PROCESSING:60 | 5/5 | 9.465 | 1.460 | 0.15 | 2 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

"""Gray and binary morphology (port of ``MorphologyProcessing``).

Entry points (as called by the original driver cases ``MORPHOLOGY_PROCESSING``):

* Cases 1-4: :func:`run_gray_dilation`, :func:`run_gray_erosion`, :func:`run_gray_closing`,
  :func:`run_gray_opening` (``RunGrayDilation`` ...): 3x3 maximum/minimum over the part of
  the window inside the image.
* Cases 5-6: :func:`run_black_top_hat_transform`, :func:`run_white_top_hat_transform`
  (``RunBlackTopHatTransform``/``RunWhiteTopHatTransform``): 3x3 binary closing/opening of
  the original's ``RunClosing``/``RunOpening`` (count of 0 or 255 pixels in the 3x3 window),
  then ``SAT_UCHAR(closed - src)`` / ``SAT_UCHAR(src - opened)``. The driver gives them the
  fixed-threshold binary image (threshold 127).
* Cases 7-54: binary dilation/erosion/closing/opening with fixed structuring elements
  (``RunBinary{Dilation,Erosion,Closing,Opening}{3by3Rect,5by5Rect,3by3Cross,5by5Cross,
  3by3Xshape,5by5Xshape,5by5Circle,5by5Diamond,3by1Horizontal,5by1Horizontal,
  1by3Vertical,1by5Vertical}SE``), one function each, e.g.
  :func:`run_binary_dilation_3by3_rect_se`. Dilation: a 0 pixel becomes 255 if any SE
  pixel is nonzero; erosion: a nonzero pixel becomes 0 if any SE pixel is 0; other pixels
  keep their value. Closing = dilation then erosion, opening = erosion then dilation.
  The driver gives them the fixed-threshold binary image (threshold 127).
* Cases 57-58: :func:`run_white_top_hat_transform_using_gray`,
  :func:`run_black_top_hat_transform_using_gray`: gray opening/closing with a square
  ``(2*method + 3)`` kernel (method 0..4 = 3x3 .. 11x11), then ``SAT_UCHAR`` differences.
* Cases 59-60: :func:`run_white_top_hat_transform_using_binary`,
  :func:`run_black_top_hat_transform_using_binary`: the same with the binary square-SE
  dilation/erosion (the driver binarizes with threshold 200 first).

The two remaining driver cases of this algorithm type are not part of this package
(licensing reasons; see the project documentation).

Conversion: the original calls no OpenCV function, so no cv2 is used. Dilation, erosion
and the top-hat differences are NumPy-vectorized with exactly the original's meaning
(only order-independent max/min/"any" reductions and uint8 comparisons):

* Gray max/min over the window clipped to the image = max/min over the image padded with
  0 (max) or 255 (min), computed separably (rows, then columns); the pad value can never
  win against the always-present center pixel.
* Binary SE dilation/erosion: the original tests "any SE pixel nonzero" (or zero) with a
  short-circuit ``||`` chain; here the same SE pixels are OR-ed as shifted boolean images
  (along each SE row, then over the SE rows). The 48 SE functions share this kernel; their
  SE masks and loop bounds were extracted mechanically from the original source (each
  3-pixel SE uses a 1-pixel border on all four sides, each 5-pixel SE a 2-pixel border, also
  for the 1-D horizontal/vertical SEs). The square-SE top hats (``MakeErosionBinaryImage``
  etc.) use it with square masks.
* ``RunClosing``/``RunOpening`` (cases 5-6, with their border test and row wrap-around) are
  Numba kernels transcribing the C loops on the flat buffer.

The tests also compare every function with literal Python transcriptions of the C loops
on many small and odd sizes.

Differences from the original (intentional):

* Inputs are never modified. ``RunBlackTopHatTransform``/``RunWhiteTopHatTransform``
  overwrite their source image with the closing/opening result (the driver passes a copy);
  here the source is left unchanged and only the top-hat image is returned.
* Intermediate images that the original only shows in a window (``Gray_Opened_Video``,
  ``Gray_Closed_Video``, ``Binary_Opened_Video``, ``Binary_Closed_Video``) are returned on
  request (``return_opened`` / ``return_closed``).
* ``RunBlackTopHatTransform``/``RunWhiteTopHatTransform`` read one byte past the end of the
  image (see below); that byte is defined as 0 here.
* ``method`` outside ``0..4`` raises ``ValueError`` (the original asserts).
* ``W * H > 720 * 480`` raises ``ValueError`` in :func:`run_black_top_hat_transform` and
  :func:`run_white_top_hat_transform`: the original's member work buffers ``mTempBuf`` and
  ``mCopySrcImage`` hold ``720 * 480`` bytes and would overflow. The other functions use
  per-call buffers and accept any size.

Original behavior reproduced on purpose:

* Binary SE functions: pixels within the SE radius of the border (1 or 2 pixels, on all
  four sides even for the 1-D SEs) are copied unchanged; images smaller than the SE are
  returned unchanged. Non-binary values are kept unless the rule above changes them.
* ``RunClosing``/``RunOpening`` (cases 5-6) treat a pixel as border if
  ``i == 0 || i == H - 1 || j == 0 || i == W - 1`` with the row index ``i`` in the last
  test (the column test ``j == W - 1`` is missing): border pixels are copied, so in tall
  images the row ``i == W - 1`` is copied, and the last column is NOT a border column. For
  ``j = W - 1`` the 3x3 window reads ``(i + n, W)``, which in the flat buffer is pixel
  ``(i + n + 1, 0)`` of the next row; for ``(H - 2, W - 1)`` that is index ``W * H``, one
  byte past the image. The original reads heap memory there (source image) and in the
  zero-initialized ``mTempBuf`` member (second pass); this port uses 0 for both.
* Gray dilation/erosion use only the window pixels inside the image (no border value; the
  identity padding above gives the same result).
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

_MAX_WORK_PIXELS = 720 * 480  # VIDEO_WIDTH * VIDEO_HEIGHT member buffers of the original


# ------------------------------------------------------------------ structuring elements
def _mask(rows: list[str]) -> np.ndarray:
    return np.array([[c == "1" for c in r] for r in rows], bool)


# Masks as drawn in MorphologyProcessing.h (checked against the pixels each function body
# reads); the loop border of each function is
# (H_border, W_border) = (1, 1) for the 3-pixel and (2, 2) for the 5-pixel SEs.
_SE = {
    "3by3_rect": (_mask(["111", "111", "111"]), 1),
    "5by5_rect": (_mask(["11111"] * 5), 2),
    "3by3_cross": (_mask(["010", "111", "010"]), 1),
    "5by5_cross": (_mask(["00100", "00100", "11111", "00100", "00100"]), 2),
    "3by3_xshape": (_mask(["101", "010", "101"]), 1),
    "5by5_xshape": (_mask(["10001", "01010", "00100", "01010", "10001"]), 2),
    "5by5_circle": (_mask(["01110", "11111", "11111", "11111", "01110"]), 2),
    "5by5_diamond": (_mask(["00100", "01110", "11111", "01110", "00100"]), 2),
    "3by1_horizontal": (_mask(["111"]), 1),
    "5by1_horizontal": (_mask(["11111"]), 2),
    "1by3_vertical": (_mask(["1", "1", "1"]), 1),
    "1by5_vertical": (_mask(["1", "1", "1", "1", "1"]), 2),
}


def _check_method(method: int) -> int:
    if isinstance(method, bool) or not isinstance(method, (int, np.integer)) or not 0 <= method <= 4:
        raise ValueError(f"method must be 0..4 (0:3x3 1:5x5 2:7x7 3:9x9 4:11x11), got {method!r}")
    return int(method)


# ------------------------------------------------------------------ NumPy kernels
def _gray_max_min(src: np.ndarray, r: int, is_max: bool) -> np.ndarray:
    """``RunGrayDilation``/``RunGrayErosion``/``MakeDilationImage``/``MakeErosionImage``:
    maximum (or minimum) over the (2r+1)^2 window clipped to the image.

    Padding with 0 (maximum) or 255 (minimum) is exact: the pad value never exceeds
    (falls below) the always-present center pixel. Computed separably (rows, then columns).
    """
    h, w = src.shape
    op = np.maximum if is_max else np.minimum
    p = np.pad(src, r, constant_values=0 if is_max else 255)
    rows = p[:, 0:w].copy()
    for dx in range(1, 2 * r + 1):
        op(rows, p[:, dx:dx + w], out=rows)
    out = rows[0:h].copy()
    for dy in range(1, 2 * r + 1):
        op(out, rows[dy:dy + h], out=out)
    return out


def _binary_morph(src: np.ndarray, mask: np.ndarray, r: int, dilate: bool) -> np.ndarray:
    """``RunBinary{Dilation,Erosion}*SE``/``Make{Dilation,Erosion}BinaryImage``.

    Copy, then for ``r <= j < H - r``, ``r <= i < W - r``: dilation sets a 0 pixel to 255 if
    any SE pixel is nonzero; erosion sets a nonzero pixel to 0 if any SE pixel is 0. The
    original evaluates "any" with a short-circuit ``||`` chain over the SE pixels; here it is
    an OR of shifted boolean images (first along each SE row, then over the SE rows), which
    reads the same pixels and gives the same result.
    """
    h, w = src.shape
    out = src.copy()
    if h <= 2 * r or w <= 2 * r:
        return out
    hit = (src != 0) if dilate else (src == 0)
    cy, cx = mask.shape[0] // 2, mask.shape[1] // 2
    acc = np.zeros((h - 2 * r, w - 2 * r), bool)
    row_or = {}
    for y in range(mask.shape[0]):
        xs = tuple(int(x) - cx for x in np.flatnonzero(mask[y]))
        if not xs:
            continue
        if xs not in row_or:
            t = np.zeros((h, w - 2 * r), bool)
            for dx in xs:
                np.logical_or(t, hit[:, r + dx:w - r + dx], out=t)
            row_or[xs] = t
        dy = y - cy
        np.logical_or(acc, row_or[xs][r + dy:h - r + dy], out=acc)
    inner = out[r:h - r, r:w - r]
    if dilate:
        np.putmask(inner, acc & (inner == 0), np.uint8(255))
    else:
        np.putmask(inner, acc & (inner != 0), np.uint8(0))
    return out


def _sat_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``SAT_UCHAR(a - b)`` for uint8 images (int difference clamped at 0)."""
    return np.where(a > b, a - b, np.uint8(0))


# ------------------------------------------------------------------ Numba kernels (cases 5-6)
@njit(cache=True)
def _count_pass(src, h, w, count_value, all_value, other_value):
    """One pass of ``RunClosing``/``RunOpening`` on the flat image ``src``.

    Border test of the original: ``i == 0 || i == H-1 || j == 0 || i == W-1`` (row index in
    the last term). Other pixels count the 3x3 window pixels equal to ``count_value``
    (flat indexing: ``(i+n)*W + (j+m)``, so ``j + 1 == W`` wraps into the next row); the
    byte past the image (index ``W*H``) is taken as 0. 9 -> ``all_value``, else
    ``other_value``.
    """
    size = h * w
    out = np.zeros(size, np.uint8)
    for i in range(h):
        for j in range(w):
            p = i * w + j
            if i == 0 or i == h - 1 or j == 0 or i == w - 1:
                out[p] = src[p]
                continue
            cnt = 0
            for n in range(-1, 2):
                for m in range(-1, 2):
                    q = (i + n) * w + (j + m)
                    v = src[q] if q < size else np.uint8(0)
                    if v == count_value:
                        cnt += 1
            out[p] = all_value if cnt == 9 else other_value
    return out


@njit(cache=True)
def _top_hat_quirk(src, closing):
    """``RunBlackTopHatTransform`` (closing) / ``RunWhiteTopHatTransform`` (opening)."""
    h, w = src.shape
    s = src.ravel()
    if closing:
        tmp = _count_pass(s, h, w, 0, 0, 255)    # "dilation": all 9 zero -> 0, else 255
        res = _count_pass(tmp, h, w, 255, 255, 0)  # "erosion": all 9 255 -> 255, else 0
    else:
        tmp = _count_pass(s, h, w, 255, 255, 0)
        res = _count_pass(tmp, h, w, 0, 0, 255)
    out = np.empty(h * w, np.uint8)
    for k in range(h * w):
        d = np.int32(res[k]) - np.int32(s[k]) if closing else np.int32(s[k]) - np.int32(res[k])
        out[k] = d if d > 0 else 0          # SAT_UCHAR of an int in [-255, 255]
    return out.reshape(h, w)


# ------------------------------------------------------------------ gray (cases 1-4)
def run_gray_dilation(src: np.ndarray) -> np.ndarray:
    """Gray dilation (``RunGrayDilation``): 3x3 maximum over the window inside the image.

    Args:
        src: (H, W) uint8 gray image.

    Returns:
        (H, W) uint8 dilated image.
    """
    return _gray_max_min(as_gray(src, "src"), 1, True)


def run_gray_erosion(src: np.ndarray) -> np.ndarray:
    """Gray erosion (``RunGrayErosion``): 3x3 minimum over the window inside the image.

    Args:
        src: (H, W) uint8 gray image.

    Returns:
        (H, W) uint8 eroded image.
    """
    return _gray_max_min(as_gray(src, "src"), 1, False)


def run_gray_closing(src: np.ndarray) -> np.ndarray:
    """Gray closing (``RunGrayClosing``): :func:`run_gray_dilation` then :func:`run_gray_erosion`.

    Args:
        src: (H, W) uint8 gray image.

    Returns:
        (H, W) uint8 closed image.
    """
    return _gray_max_min(_gray_max_min(as_gray(src, "src"), 1, True), 1, False)


def run_gray_opening(src: np.ndarray) -> np.ndarray:
    """Gray opening (``RunGrayOpening``): :func:`run_gray_erosion` then :func:`run_gray_dilation`.

    Args:
        src: (H, W) uint8 gray image.

    Returns:
        (H, W) uint8 opened image.
    """
    return _gray_max_min(_gray_max_min(as_gray(src, "src"), 1, False), 1, True)


# ------------------------------------------------------------------ binary top hat (cases 5-6)
def _check_work_size(src: np.ndarray) -> None:
    h, w = src.shape
    if w * h > _MAX_WORK_PIXELS:
        raise ValueError(f"W * H = {w * h} exceeds the original 720x480 work buffers")


def run_black_top_hat_transform(src: np.ndarray) -> np.ndarray:
    """Black top hat of a binary image (``RunBlackTopHatTransform``): ``SAT_UCHAR(closing - src)``.

    The closing is the original's ``RunClosing`` (3x3 window counts, with its border test and
    row wrap-around, see the module docstring). Meant for 0/255 images.

    Args:
        src: (H, W) uint8 binary image, ``W * H <= 720 * 480`` (original work buffers).

    Returns:
        (H, W) uint8 black top-hat image. ``src`` is not modified.

    Raises:
        ValueError: ``W * H > 720 * 480``.
    """
    src = as_gray(src, "src")
    _check_work_size(src)
    return _top_hat_quirk(src, True)


def run_white_top_hat_transform(src: np.ndarray) -> np.ndarray:
    """White top hat of a binary image (``RunWhiteTopHatTransform``): ``SAT_UCHAR(src - opening)``.

    The opening is the original's ``RunOpening`` (3x3 window counts, with its border test
    and row wrap-around, see the module docstring). Meant for 0/255 images.

    Args:
        src: (H, W) uint8 binary image, ``W * H <= 720 * 480`` (original work buffers).

    Returns:
        (H, W) uint8 white top-hat image. ``src`` is not modified.

    Raises:
        ValueError: ``W * H > 720 * 480``.
    """
    src = as_gray(src, "src")
    _check_work_size(src)
    return _top_hat_quirk(src, False)


# ------------------------------------------------------------------ binary SE family (cases 7-54)
def _se_dilate(src, se):
    mask, r = _SE[se]
    return _binary_morph(src, mask, r, True)


def _se_erode(src, se):
    mask, r = _SE[se]
    return _binary_morph(src, mask, r, False)


_OPS = {
    "dilation": lambda s, se: _se_dilate(s, se),
    "erosion": lambda s, se: _se_erode(s, se),
    "closing": lambda s, se: _se_erode(_se_dilate(s, se), se),
    "opening": lambda s, se: _se_dilate(_se_erode(s, se), se),
}
_OP_DOC = {
    "dilation": "a 0 pixel becomes 255 if any SE pixel is nonzero",
    "erosion": "a nonzero pixel becomes 0 if any SE pixel is 0",
    "closing": "dilation, then erosion of the result",
    "opening": "erosion, then dilation of the result",
}


def _make_se_function(op: str, se: str, original: str):
    rows = ", ".join("[" + "".join("1" if v else "0" for v in row) + "]" for row in _SE[se][0])
    border = _SE[se][1]

    def f(src: np.ndarray) -> np.ndarray:
        return _OPS[op](as_gray(src, "src"), se)

    f.__name__ = f.__qualname__ = f"run_binary_{op}_{se}_se"
    f.__module__ = __name__
    f.__doc__ = (
        f"Binary {op} with the {se.replace('_', ' ')} structuring element {rows} (``{original}``).\n\n"
        f"    {_OP_DOC[op][0].upper() + _OP_DOC[op][1:]}; only pixels at least {border} pixel(s) from\n"
        f"    every image border are processed, the others are copied.\n\n"
        f"    Args:\n        src: (H, W) uint8 image (0/255 binary in the original driver).\n\n"
        f"    Returns:\n        (H, W) uint8 result.\n    ")
    return f


run_binary_dilation_3by3_rect_se = _make_se_function("dilation", "3by3_rect", "RunBinaryDilation3by3RectSE")
run_binary_erosion_3by3_rect_se = _make_se_function("erosion", "3by3_rect", "RunBinaryErosion3by3RectSE")
run_binary_closing_3by3_rect_se = _make_se_function("closing", "3by3_rect", "RunBinaryClosing3by3RectSE")
run_binary_opening_3by3_rect_se = _make_se_function("opening", "3by3_rect", "RunBinaryOpening3by3RectSE")
run_binary_dilation_5by5_rect_se = _make_se_function("dilation", "5by5_rect", "RunBinaryDilation5by5RectSE")
run_binary_erosion_5by5_rect_se = _make_se_function("erosion", "5by5_rect", "RunBinaryErosion5by5RectSE")
run_binary_closing_5by5_rect_se = _make_se_function("closing", "5by5_rect", "RunBinaryClosing5by5RectSE")
run_binary_opening_5by5_rect_se = _make_se_function("opening", "5by5_rect", "RunBinaryOpening5by5RectSE")
run_binary_dilation_3by3_cross_se = _make_se_function("dilation", "3by3_cross", "RunBinaryDilation3by3CrossSE")
run_binary_erosion_3by3_cross_se = _make_se_function("erosion", "3by3_cross", "RunBinaryErosion3by3CrossSE")
run_binary_closing_3by3_cross_se = _make_se_function("closing", "3by3_cross", "RunBinaryClosing3by3CrossSE")
run_binary_opening_3by3_cross_se = _make_se_function("opening", "3by3_cross", "RunBinaryOpening3by3CrossSE")
run_binary_dilation_5by5_cross_se = _make_se_function("dilation", "5by5_cross", "RunBinaryDilation5by5CrossSE")
run_binary_erosion_5by5_cross_se = _make_se_function("erosion", "5by5_cross", "RunBinaryErosion5by5CrossSE")
run_binary_closing_5by5_cross_se = _make_se_function("closing", "5by5_cross", "RunBinaryClosing5by5CrossSE")
run_binary_opening_5by5_cross_se = _make_se_function("opening", "5by5_cross", "RunBinaryOpening5by5CrossSE")
run_binary_dilation_3by3_xshape_se = _make_se_function("dilation", "3by3_xshape", "RunBinaryDilation3by3XshapeSE")
run_binary_erosion_3by3_xshape_se = _make_se_function("erosion", "3by3_xshape", "RunBinaryErosion3by3XshapeSE")
run_binary_closing_3by3_xshape_se = _make_se_function("closing", "3by3_xshape", "RunBinaryClosing3by3XshapeSE")
run_binary_opening_3by3_xshape_se = _make_se_function("opening", "3by3_xshape", "RunBinaryOpening3by3XshapeSE")
run_binary_dilation_5by5_xshape_se = _make_se_function("dilation", "5by5_xshape", "RunBinaryDilation5by5XshapeSE")
run_binary_erosion_5by5_xshape_se = _make_se_function("erosion", "5by5_xshape", "RunBinaryErosion5by5XshapeSE")
run_binary_closing_5by5_xshape_se = _make_se_function("closing", "5by5_xshape", "RunBinaryClosing5by5XshapeSE")
run_binary_opening_5by5_xshape_se = _make_se_function("opening", "5by5_xshape", "RunBinaryOpening5by5XshapeSE")
run_binary_dilation_5by5_circle_se = _make_se_function("dilation", "5by5_circle", "RunBinaryDilation5by5CircleSE")
run_binary_erosion_5by5_circle_se = _make_se_function("erosion", "5by5_circle", "RunBinaryErosion5by5CircleSE")
run_binary_closing_5by5_circle_se = _make_se_function("closing", "5by5_circle", "RunBinaryClosing5by5CircleSE")
run_binary_opening_5by5_circle_se = _make_se_function("opening", "5by5_circle", "RunBinaryOpening5by5CircleSE")
run_binary_dilation_5by5_diamond_se = _make_se_function("dilation", "5by5_diamond", "RunBinaryDilation5by5DiamondSE")
run_binary_erosion_5by5_diamond_se = _make_se_function("erosion", "5by5_diamond", "RunBinaryErosion5by5DiamondSE")
run_binary_closing_5by5_diamond_se = _make_se_function("closing", "5by5_diamond", "RunBinaryClosing5by5DiamondSE")
run_binary_opening_5by5_diamond_se = _make_se_function("opening", "5by5_diamond", "RunBinaryOpening5by5DiamondSE")
run_binary_dilation_3by1_horizontal_se = _make_se_function("dilation", "3by1_horizontal",
                                                           "RunBinaryDilation3by1HorizontalSE")
run_binary_erosion_3by1_horizontal_se = _make_se_function("erosion", "3by1_horizontal",
                                                          "RunBinaryErosion3by1HorizontalSE")
run_binary_closing_3by1_horizontal_se = _make_se_function("closing", "3by1_horizontal",
                                                          "RunBinaryClosing3by1HorizontalSE")
run_binary_opening_3by1_horizontal_se = _make_se_function("opening", "3by1_horizontal",
                                                          "RunBinaryOpening3by1HorizontalSE")
run_binary_dilation_5by1_horizontal_se = _make_se_function("dilation", "5by1_horizontal",
                                                           "RunBinaryDilation5by1HorizontalSE")
run_binary_erosion_5by1_horizontal_se = _make_se_function("erosion", "5by1_horizontal",
                                                          "RunBinaryErosion5by1HorizontalSE")
run_binary_closing_5by1_horizontal_se = _make_se_function("closing", "5by1_horizontal",
                                                          "RunBinaryClosing5by1HorizontalSE")
run_binary_opening_5by1_horizontal_se = _make_se_function("opening", "5by1_horizontal",
                                                          "RunBinaryOpening5by1HorizontalSE")
run_binary_dilation_1by3_vertical_se = _make_se_function("dilation", "1by3_vertical", "RunBinaryDilation1by3VerticalSE")
run_binary_erosion_1by3_vertical_se = _make_se_function("erosion", "1by3_vertical", "RunBinaryErosion1by3VerticalSE")
run_binary_closing_1by3_vertical_se = _make_se_function("closing", "1by3_vertical", "RunBinaryClosing1by3VerticalSE")
run_binary_opening_1by3_vertical_se = _make_se_function("opening", "1by3_vertical", "RunBinaryOpening1by3VerticalSE")
run_binary_dilation_1by5_vertical_se = _make_se_function("dilation", "1by5_vertical", "RunBinaryDilation1by5VerticalSE")
run_binary_erosion_1by5_vertical_se = _make_se_function("erosion", "1by5_vertical", "RunBinaryErosion1by5VerticalSE")
run_binary_closing_1by5_vertical_se = _make_se_function("closing", "1by5_vertical", "RunBinaryClosing1by5VerticalSE")
run_binary_opening_1by5_vertical_se = _make_se_function("opening", "1by5_vertical", "RunBinaryOpening1by5VerticalSE")


# ------------------------------------------------------------------ square-kernel top hats (cases 57-60)
def run_white_top_hat_transform_using_gray(image: np.ndarray, method: Literal[0, 1, 2, 3, 4] = 1, *,
                                           return_opened: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Gray white top hat (``RunWhiteTopHatTransformUsingGray``): ``SAT_UCHAR(image - opening)``.

    The opening is ``MakeOpeningImage``: minimum then maximum over a square window of side
    ``2 * method + 3`` clipped to the image.

    Args:
        image: (H, W) uint8 gray image.
        method: Square kernel size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The
            default 1 is the driver value.
        return_opened: Also return the opening (the original's ``Gray_Opened_Video`` window).

    Returns:
        (H, W) uint8 top-hat image, or ``(top_hat, opened)`` if ``return_opened``.

    Raises:
        ValueError: ``method`` outside 0..4 (the original asserts).
    """
    r = _check_method(method) + 1
    image = as_gray(image)
    opened = _gray_max_min(_gray_max_min(image, r, False), r, True)
    out = _sat_diff(image, opened)
    return (out, opened) if return_opened else out


def run_black_top_hat_transform_using_gray(image: np.ndarray, method: Literal[0, 1, 2, 3, 4] = 1, *,
                                           return_closed: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Gray black top hat (``RunBlackTopHatTransformUsingGray``): ``SAT_UCHAR(closing - image)``.

    The closing is ``MakeClosingImage``: maximum then minimum over a square window of side
    ``2 * method + 3`` clipped to the image.

    Args:
        image: (H, W) uint8 gray image.
        method: Square kernel size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The
            default 1 is the driver value.
        return_closed: Also return the closing (the original's ``Gray_Closed_Video`` window).

    Returns:
        (H, W) uint8 top-hat image, or ``(top_hat, closed)`` if ``return_closed``.

    Raises:
        ValueError: ``method`` outside 0..4 (the original asserts).
    """
    r = _check_method(method) + 1
    image = as_gray(image)
    closed = _gray_max_min(_gray_max_min(image, r, True), r, False)
    out = _sat_diff(closed, image)
    return (out, closed) if return_closed else out


def run_white_top_hat_transform_using_binary(image: np.ndarray, method: Literal[0, 1, 2, 3, 4] = 1, *,
                                             return_opened: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Binary white top hat (``RunWhiteTopHatTransformUsingBinary``): ``SAT_UCHAR(image - opening)``.

    The opening is ``MakeOpeningBinaryImage``: binary erosion then dilation with a square SE
    of side ``2 * method + 3`` (pixels within ``method + 1`` of the border are copied).

    Args:
        image: (H, W) uint8 binary image (0/255 in the original driver).
        method: Square SE size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The
            default 1 is the driver value.
        return_opened: Also return the opening (the original's ``Binary_Opened_Video`` window).

    Returns:
        (H, W) uint8 top-hat image, or ``(top_hat, opened)`` if ``return_opened``.

    Raises:
        ValueError: ``method`` outside 0..4 (the original asserts).
    """
    r = _check_method(method) + 1
    sq = np.ones((2 * r + 1, 2 * r + 1), bool)
    image = as_gray(image)
    opened = _binary_morph(_binary_morph(image, sq, r, False), sq, r, True)
    out = _sat_diff(image, opened)
    return (out, opened) if return_opened else out


def run_black_top_hat_transform_using_binary(image: np.ndarray, method: Literal[0, 1, 2, 3, 4] = 4, *,
                                             return_closed: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Binary black top hat (``RunBlackTopHatTransformUsingBinary``): ``SAT_UCHAR(closing - image)``.

    The closing is ``MakeClosingBinaryImage``: binary dilation then erosion with a square SE
    of side ``2 * method + 3`` (pixels within ``method + 1`` of the border are copied).

    Args:
        image: (H, W) uint8 binary image (0/255 in the original driver).
        method: Square SE size, 0:3x3 1:5x5 2:7x7 3:9x9 4:11x11 (header comment). The
            default 4 is the driver value.
        return_closed: Also return the closing (the original's ``Binary_Closed_Video`` window).

    Returns:
        (H, W) uint8 top-hat image, or ``(top_hat, closed)`` if ``return_closed``.

    Raises:
        ValueError: ``method`` outside 0..4 (the original asserts).
    """
    r = _check_method(method) + 1
    sq = np.ones((2 * r + 1, 2 * r + 1), bool)
    image = as_gray(image)
    closed = _binary_morph(_binary_morph(image, sq, r, True), sq, r, False)
    out = _sat_diff(closed, image)
    return (out, closed) if return_closed else out

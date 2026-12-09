"""Basic image processing utilities (port of ``ImageProcessing``).

Half-size reduction, ROI extraction, left/right split and two resize methods of the
original code. Inputs are uint8 gray images of shape (H, W).

``ROISelector`` (interactive mouse ROI selection, driver case ROI_EXTRACTION:3) is not
ported: it is a GUI loop, not an algorithm.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .._c import as_gray

# ImageProcessing.cpp: fixed-size static tables of the bilinear "CV-like" resize.
_MAX_WIDTH = 720
_MAX_HEIGHT = 480
_COEF_BITS = 11
_COEF_SCALE = 1 << _COEF_BITS


def make_half_size_image_using_mean(image: np.ndarray) -> np.ndarray:
    """Halve both dimensions by averaging each 2x2 block (integer mean, floor).

    For odd sizes the last row/column is ignored (output is (H//2, W//2)).

    Args:
        image: uint8 gray image (H, W).
    """
    src = as_gray(image).astype(np.int32)
    h2, w2 = src.shape[0] // 2, src.shape[1] // 2
    blk = src[: 2 * h2, : 2 * w2]
    s = blk[0::2, 0::2] + blk[0::2, 1::2] + blk[1::2, 0::2] + blk[1::2, 1::2]
    return (s >> 2).astype(np.uint8)


def extract_roi_image(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Copy the rectangle with upper-left corner (x, y) and the given size.

    Args:
        image: uint8 gray image (H, W).
        x: Left column of the rectangle.
        y: Top row of the rectangle.
        width: Width of the rectangle in pixels.
        height: Height of the rectangle in pixels.
    """
    src = as_gray(image)
    return src[y : y + height, x : x + width].copy()


def separate_left_and_right_region(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split into the left half and the horizontally mirrored right half.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        (left, right_mirrored), each of shape (H, W//2). ``right_mirrored[:, x]`` is
        column ``W - 1 - x`` of the input.
    """
    src = as_gray(image)
    half = src.shape[1] // 2
    return src[:, :half].copy(), src[:, ::-1][:, :half].copy()


def resize_image_using_nearest_neighbor(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbor resize with ``x = W*i // width`` (integer arithmetic).

    Args:
        image: uint8 gray image (H, W).
        width: Width of the output in pixels.
        height: Height of the output in pixels.
    """
    src = as_gray(image)
    h, w = src.shape
    xs = (w * np.arange(width, dtype=np.int64)) // width
    ys = (h * np.arange(height, dtype=np.int64)) // height
    return src[ys[:, None], xs[None, :]]


@njit(cache=True)
def _ifloor(v):
    i = np.int32(v)
    return i - 1 if i > v else i


@njit(cache=True)
def _resize_bilinear_cv(src, dst_w, dst_h):
    src_h, src_w = src.shape
    x_scale = np.float32(src_w) / np.float32(dst_w)
    y_scale = np.float32(src_h) / np.float32(dst_h)
    dx2sx = np.zeros(_MAX_WIDTH, np.int32)
    dy2sy = np.zeros(_MAX_HEIGHT, np.int32)
    xw = np.zeros(_MAX_WIDTH * 2, np.int16)
    yw = np.zeros(_MAX_HEIGHT * 2, np.int16)
    # ComputeResizeParam
    x_max = dst_w
    for dx in range(dst_w):
        fx = np.float32((dx + 0.5) * x_scale - 0.5)
        sx = _ifloor(fx)
        fx = np.float32(fx - np.float32(sx))  # C: float -= int stays float
        if sx + 1 >= src_w:
            x_max = min(x_max, dx)
            fx = np.float32(0.0)
            sx = src_w - 1
        dx2sx[dx] = sx
        xw[dx * 2] = np.int16((1.0 - fx) * _COEF_SCALE)
        xw[dx * 2 + 1] = np.int16(fx * _COEF_SCALE)
    for dy in range(dst_h):
        fy = np.float32((dy + 0.5) * y_scale - 0.5)
        sy = _ifloor(fy)
        fy = np.float32(fy - np.float32(sy))
        dy2sy[dy] = sy
        yw[dy * 2] = np.int16((1.0 - fy) * _COEF_SCALE)
        yw[dy * 2 + 1] = np.int16(fy * _COEF_SCALE)

    dst = np.zeros((dst_h, dst_w), np.uint8)
    row_a = np.zeros(_MAX_WIDTH, np.uint8)
    row_b = np.zeros(_MAX_WIDTH, np.uint8)
    hw_a = np.zeros(_MAX_WIDTH, np.int64)  # unsigned int in the original (never negative here)
    hw_b = np.zeros(_MAX_WIDTH, np.int64)
    prev0, prev1 = -1, -1

    for dy in range(dst_h):
        ya = dy2sy[dy]
        yb = ya + 1
        ya = (ya if ya < src_h else src_h - 1) if ya >= 0 else 0  # iCLIP
        yb = (yb if yb < src_h else src_h - 1) if yb >= 0 else 0
        b0 = np.int64(yw[dy * 2])
        b1 = np.int64(yw[dy * 2 + 1])
        compute = False
        if ya > prev1:
            prev0, prev1 = ya, yb
            for i in range(src_w):
                row_a[i] = src[ya, i]
                row_b[i] = src[yb, i]
            _height_weight(row_a, hw_a, x_max, dst_w, dx2sx, xw)
            _height_weight(row_b, hw_b, x_max, dst_w, dx2sx, xw)
            compute = True
        elif ya == prev1:
            prev0, prev1 = ya, yb
            for i in range(dst_w):
                hw_a[i] = hw_b[i]
            # Original copies only dst_w (not src_w) samples of the new row; the rest of
            # row_b keeps values of the previously loaded row (reproduced on purpose).
            for i in range(dst_w):
                row_b[i] = src[yb, i]
            _height_weight(row_b, hw_b, x_max, dst_w, dx2sx, xw)
            compute = True
        elif ya == prev0 and yb == prev1:
            compute = True
        if compute:
            for i in range(dst_w):
                v = (((b0 * (hw_a[i] >> 4)) >> 16) + ((b1 * (hw_b[i] >> 4)) >> 16) + 2) >> 2
                dst[dy, i] = np.uint8(v & 0xFF)
    return dst


@njit(cache=True)
def _height_weight(row, out, x_max, dst_w, dx2sx, xw):
    dx = 0
    while dx < x_max:
        sx = dx2sx[dx]
        out[dx] = np.int64(row[sx]) * xw[dx * 2] + np.int64(row[sx + 1]) * xw[dx * 2 + 1]
        dx += 1
    while dx < dst_w:
        out[dx] = np.int64(row[dx2sx[dx]]) * _COEF_SCALE
        dx += 1


def resize_image_using_bilinear_cv(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fixed-point bilinear resize modeled on OpenCV's ``INTER_LINEAR`` (11-bit weights).

    Reproduces the original exactly, including its row-cache behavior: when two
    consecutive output rows share a source row, only ``width`` samples of the next
    source row are reloaded (see docs/algorithms/image_processing.md).

    Args:
        image: uint8 gray image (H, W).
        width: Width of the output in pixels.
        height: Height of the output in pixels.

    Raises:
        ValueError: if the input is wider than 720 or the output taller than 480 (the
            original uses fixed 720/480-entry tables).
    """
    src = as_gray(image)
    if src.shape[1] > _MAX_WIDTH or width > _MAX_WIDTH or height > _MAX_HEIGHT:
        raise ValueError("resize_image_using_bilinear_cv supports widths <= 720 and heights <= 480")
    return _resize_bilinear_cv(src, int(width), int(height))

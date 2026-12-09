"""Global gray statistics (port of ``ImageRepresentation``, cases 10-13).

Every function takes a uint8 gray image (H, W):

  10 :func:`get_global_avg_in_image`, :func:`get_global_std_dev_in_image`
  11 :func:`get_global_min_intensity_in_image`, :func:`get_global_max_intensity_in_image`,
  :func:`get_global_intensity_sum`
  12 :func:`get_global_pixel_percentage`
  13 :func:`get_global_black_and_white_percentage`

The driver draws the values as text on a copy of the input; the drawing is not ported. The local
binary patterns (case 2) are in :mod:`dip_algo.edges_features.local_binary_pattern`, the Gaussian convolutions in
:mod:`dip_algo.filtering.gaussian_convolution` (case 23) and :mod:`dip_algo.filtering.exact_gaussian` (case 24).

Conversion: integer statistics with NumPy, the float32 sum of the standard deviation as a
Numba loop in the original's order (no fastmath): it loses precision over many pixels, as in the
original.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32


def _gray(image) -> np.ndarray:
    src = as_gray(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    return src


def get_global_avg_in_image(image: np.ndarray) -> np.float32:
    """Mean gray value (``GetGlobalAvgInImage``, case 10).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The mean.
    """
    src = _gray(image)
    return F32(int(src.sum(dtype=np.int64))) / F32(src.size)


@njit(cache=True)
def _k_sq_sum(src, mean):
    # One term per gray level; the sum itself runs over the pixels in order.
    terms = np.empty(256, F32)
    for v in range(256):
        d = F32(mean - F32(v))
        terms[v] = d * d
    total = F32(0.0)
    for y in range(src.shape[0]):
        for x in range(src.shape[1]):
            total += terms[src[y, x]]
    return total


def get_global_std_dev_in_image(image: np.ndarray) -> np.float32:
    """Population standard deviation (``GetGlobalStdDevInImage``, case 10).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The standard deviation.
    """
    src = _gray(image)
    return F32(math.sqrt(_k_sq_sum(src, get_global_avg_in_image(src)) / F32(src.size)))


def get_global_min_intensity_in_image(image: np.ndarray) -> int:
    """Minimum gray value (``GetGlobalMinIntensityInImage``, case 11).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The minimum.
    """
    return int(_gray(image).min())


def get_global_max_intensity_in_image(image: np.ndarray) -> int:
    """Maximum gray value (``GetGlobalMaxIntensityInImage``, case 11).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The maximum.
    """
    return int(_gray(image).max())


def get_global_intensity_sum(image: np.ndarray) -> int:
    """Sum of the gray values (``GetGlobalIntensitySum``, case 11).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The sum.
    """
    return int(_gray(image).sum(dtype=np.int64))


def _percentage(count, size):
    return F32(F32(count) / F32(size)) * F32(100.0)


def get_global_pixel_percentage(image: np.ndarray, intensity_threshold: int = 128) -> tuple[np.float32, int, int]:
    """Percentage of pixels at or above a threshold (``GetGlobalPixelPercentage``, case 12).

    Args:
        image: uint8 gray image (H, W).
        intensity_threshold: 0 to 255 (the driver uses 128).

    Returns:
        (percentage, number of pixels, number of pixels >= threshold).
    """
    src = _gray(image)
    if not 0 <= intensity_threshold <= 255:
        raise ValueError("intensity_threshold must be in [0, 255]")
    count = int(np.count_nonzero(src >= intensity_threshold))
    return _percentage(count, src.size), src.size, count


def get_global_black_and_white_percentage(image: np.ndarray) -> tuple[np.float32, np.float32, int, int, int]:
    """Percentages of the pixels that are 0 and 255 (``GetGlobalBlackAndWhitePercentage``, case 13).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        (black percentage, white percentage, number of pixels, of black and of white pixels).
    """
    src = _gray(image)
    black, white = int(np.count_nonzero(src == 0)), int(np.count_nonzero(src == 255))
    return _percentage(black, src.size), _percentage(white, src.size), src.size, black, white

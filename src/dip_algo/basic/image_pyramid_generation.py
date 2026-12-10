"""Basic 4-level image pyramid (port of ``ImagePyramidGeneration``).

:func:`make_basic_image_pyramid` reproduces ``MakeBasicImagePyramid``: level 0 is a copy
of the gray input, each further level averages 2x2 blocks of the previous one
(``(a + b + c + d) >> 2``, no Gaussian filtering). Numba loop mirroring the C code.

Difference from the original: the original fixes the level sizes in the constructor from
``VIDEO_WIDTH x VIDEO_HEIGHT`` (720x480) and always ``memcpy``s 720*480 bytes from the
source, so only 720x480 input gives a meaningful result (smaller inputs read past the source
buffer, larger ones are read with the wrong row stride). This port takes the level sizes from
the input: level ``k`` is ``(H >> k, W >> k)``. For 720x480 input the result is the
original's.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .._c import as_gray

# ImagePyramidGenerationConfig.h (a structural constant, not a tunable parameter).
MAX_PYRAMID_LEVEL_NUMBER = 4


@njit(cache=True)
def _half_size(src, half):
    hh, hw = half.shape
    for i in range(hh):
        for j in range(hw):
            # SAT_UCHAR(sum >> 2) is a no-op: the average of four uchar values is <= 255.
            half[i, j] = (np.int32(src[2 * i, 2 * j]) + src[2 * i, 2 * j + 1]
                          + src[2 * i + 1, 2 * j] + src[2 * i + 1, 2 * j + 1]) >> 2


def make_half_size_image_for_pyramid(src: np.ndarray) -> np.ndarray:
    """``MakeHalfSizeImageForPyramid``: average each 2x2 block into one pixel.

    Args:
        src: uint8 (H, W) gray image.

    Returns:
        uint8 (H >> 1, W >> 1) image with ``(a + b + c + d) >> 2`` per block (truncating
        average; an odd last row/column is ignored).
    """
    src = as_gray(src, "src")
    hh, hw = src.shape[0] >> 1, src.shape[1] >> 1
    half = np.empty((hh, hw), np.uint8)
    _half_size(src, half)
    return half


def make_basic_image_pyramid(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``MakeBasicImagePyramid``: build the 4-level pyramid of a gray image.

    Args:
        gray: uint8 (H, W) gray image.

    Returns:
        ``(level0, level1, level2, level3)``: uint8 images of ``(H >> k, W >> k)`` pixels
        (720x480, 360x240, 180x120 and 90x60 for 720x480 input); level 0 is a copy of the
        input, every further level is the 2x2 block average of the previous level (an odd
        last row/column is ignored).
    """
    gray = as_gray(gray, "gray")
    levels = [gray.copy()]
    for _ in range(1, MAX_PYRAMID_LEVEL_NUMBER):
        levels.append(make_half_size_image_for_pyramid(levels[-1]))
    return tuple(levels)

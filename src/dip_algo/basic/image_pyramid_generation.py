"""Basic 4-level image pyramid (port of ``ImagePyramidGeneration``).

:func:`make_basic_image_pyramid` reproduces ``MakeBasicImagePyramid``: level 0 is a copy
of the gray input, each further level averages 2x2 blocks of the previous one
(``(a + b + c + d) >> 2``, no Gaussian filtering). Numba loop mirroring the C code.

Size restriction (original behavior): the pyramid level sizes are fixed in the
constructor from ``VIDEO_WIDTH x VIDEO_HEIGHT`` (720x480), not from the input.
``MakeBasicImagePyramid`` always ``memcpy``s 720*480 bytes from the source buffer and
treats it as 720 pixels wide. A smaller input therefore makes the original read past
the end of the source buffer (segfault on the small synthetic inputs, heap garbage in
the output on the larger test images), and a larger one would be reinterpreted with the
wrong row stride. Only 720x480 input gives a meaningful result, so this port raises
``ValueError`` for any other size.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .._c import as_gray

# AlgoSetting.h: the pyramid sizes are derived from VIDEO_WIDTH x VIDEO_HEIGHT.
_VIDEO_WIDTH, _VIDEO_HEIGHT = 720, 480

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
    """``MakeBasicImagePyramid``: build the 4-level pyramid of a 720x480 gray image.

    Args:
        gray: uint8 (480, 720) gray image.

    Returns:
        ``(level0, level1, level2, level3)``: uint8 images of 720x480, 360x240, 180x120
        and 90x60 pixels; level 0 is a copy of the input, every further level is the
        2x2 block average of the previous level.

    Raises:
        ValueError: if the input is not a uint8 (480, 720) array (the original level
            sizes are fixed to 720x480, see the module docstring).
    """
    gray = as_gray(gray, "gray")
    if gray.shape != (_VIDEO_HEIGHT, _VIDEO_WIDTH):
        raise ValueError(
            f"gray must be {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} (the original pyramid has fixed "
            f"720x480 levels), got {gray.shape[1]}x{gray.shape[0]}")
    levels = [gray.copy()]
    for _ in range(1, MAX_PYRAMID_LEVEL_NUMBER):
        levels.append(make_half_size_image_for_pyramid(levels[-1]))
    return tuple(levels)

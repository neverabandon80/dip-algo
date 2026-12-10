"""Mask-convolution blurring of gray images (port of ``ImageBlurring``).

Entry points, one per driver case:

* :func:`make_blurring_image` - n x n box mean (n = 3, 5, 7).
* :func:`run_uniform_filtering` - 5x5 rectangular / circular / triangular / pyramidal
  "uniform" masks.
* :func:`run_bartlett_filtering` - separable Bartlett (triangle) masks, 3x3 or 5x5.
* :func:`run_fast_3by3_blurring` - integer sliding-window mean of the 8 neighbors.

The first three share :func:`run_convolution_for_blur` (Numba loop, C ``double``
arithmetic and summation order kept in float64). The original quirks are reproduced on
purpose:

* The convolution result of the window whose top-left corner is ``(i, j)`` is stored at
  ``(i, j)`` (not at the window center), i.e. the output is shifted up-left by half the
  mask size, and only ``i < height - maskHeight``, ``j < width - maskWidth`` are written
  (the last valid row/column of windows is skipped). Pixels not written keep the
  zero-initialized buffer content, so they are 0 here.
* The pyramidal mask is not symmetric (its last row is ``0 0 1 2 0``) and its weights
  sum to 27 while it is divided by 25.
* The fast 3x3 blur writes ``(sum of the 3x3 window - center) >> 3`` to the interior
  only; the one-pixel border stays 0.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit

from .._c import Compat, as_gray, check_compat

# ImageBlurringConfig.h: method selectors of MakeBlurringImage / RunBartlettFiltering.
MASK_SIZE_3 = 0
MASK_SIZE_5 = 1
MASK_SIZE_7 = 2

# RunUniformFiltering mask weights and divisors (method 0..3).
_UNIFORM_MASKS = (
    ([1.0] * 25, 25.0),
    ([0.0, 1.0, 1.0, 1.0, 0.0,
      1.0, 1.0, 1.0, 1.0, 1.0,
      1.0, 1.0, 1.0, 1.0, 1.0,
      1.0, 1.0, 1.0, 1.0, 1.0,
      0.0, 1.0, 1.0, 1.0, 0.0], 25.0),
    ([1.0, 2.0, 3.0, 2.0, 1.0,
      2.0, 4.0, 6.0, 4.0, 2.0,
      3.0, 6.0, 9.0, 6.0, 3.0,
      2.0, 4.0, 6.0, 4.0, 2.0,
      1.0, 2.0, 3.0, 2.0, 1.0], 81.0),
    # Original quirk: asymmetric last row, weights sum to 27.
    ([0.0, 0.0, 1.0, 0.0, 0.0,
      0.0, 2.0, 2.0, 2.0, 0.0,
      1.0, 2.0, 5.0, 2.0, 1.0,
      0.0, 2.0, 2.0, 2.0, 0.0,
      0.0, 0.0, 1.0, 2.0, 0.0], 25.0),
)
# compat="fixed": the pyramidal mask with the last row mirrored from the first (sum 25).
_PYRAMIDAL_FIXED = ([0.0, 0.0, 1.0, 0.0, 0.0,
                     0.0, 2.0, 2.0, 2.0, 0.0,
                     1.0, 2.0, 5.0, 2.0, 1.0,
                     0.0, 2.0, 2.0, 2.0, 0.0,
                     0.0, 0.0, 1.0, 0.0, 0.0], 25.0)


@njit(cache=True)
def _k_convolution(image, mask, out, fixed):
    """Loop of ``RunConvolutionForBlur`` / ``RunConvolutionForSharpen`` (identical code).

    ``fixed``: every window that fits, result at the window center.
    """
    height, width = image.shape
    mh, mw = mask.shape
    extra = 1 if fixed else 0
    oy, ox = (mh // 2, mw // 2) if fixed else (0, 0)
    for i in range(height - mh + extra):
        for j in range(width - mw + extra):
            var = 0.0
            for m in range(mh):
                for n in range(mw):
                    var += np.float64(image[m + i, n + j]) * mask[m, n]
            new_var = int(var + 0.5)  # C (int) truncates toward zero
            # SAT_UCHAR on an int
            if new_var < 0:
                new_var = 0
            elif new_var > 255:
                new_var = 255
            out[i + oy, j + ox] = new_var


def run_convolution_for_blur(image: np.ndarray, mask: np.ndarray, *, compat: Compat = "original") -> np.ndarray:
    """Convolve a gray image with a float64 mask the way ``RunConvolutionForBlur`` does.

    For every window with top-left corner ``(i, j)``, ``0 <= i < H - maskHeight`` and
    ``0 <= j < W - maskWidth``, the sum of ``pixel * weight`` (float64, row-major
    order) is rounded with ``(int)(var + 0.5)``, clamped to [0, 255] and stored at
    ``(i, j)``. All other pixels are 0.

    Args:
        image: (H, W) uint8 gray image.
        mask: (maskHeight, maskWidth) weights (converted to float64).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 result image.

    Compat:
        ``"original"`` stores the result of the window with top-left corner ``(i, j)`` at
        ``(i, j)``, so the output is shifted up-left by half the mask size, and skips the
        last row and column of windows.

        ``"fixed"`` stores it at the window center ``(i + maskHeight // 2, j + maskWidth // 2)``
        and computes every window that fits in the image. The border where the window does
        not fit stays 0 in both.
    """
    check_compat(compat)
    image = as_gray(image)
    mask = np.ascontiguousarray(mask, dtype=np.float64)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    out = np.zeros(image.shape, np.uint8)
    _k_convolution(image, mask, out, compat == "fixed")
    return out


def make_blurring_image(
    image: np.ndarray, method: Literal[0, 1, 2] = MASK_SIZE_3, *, compat: Compat = "original"
) -> np.ndarray:
    """Box-mean blur (``MakeBlurringImage``).

    Args:
        image: (H, W) uint8 gray image.
        method: ``MASK_SIZE_3`` (0), ``MASK_SIZE_5`` (1) or ``MASK_SIZE_7`` (2).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 blurred image (shifted up-left in ``"original"``, see Compat).

    Compat:
        ``"original"`` shifts the output up-left by half the mask size and skips the last row
        and column of windows (see :func:`run_convolution_for_blur`).

        ``"fixed"`` stores the result at the window center and computes every window that fits.
    """
    check_compat(compat)
    sizes = {MASK_SIZE_3: 3, MASK_SIZE_5: 5, MASK_SIZE_7: 7}
    if method not in sizes:
        # The original would use a 0x0 mask and write an all-zero image.
        raise ValueError(f"method must be 0, 1 or 2, got {method}")
    n = sizes[method]
    mask = np.full((n, n), 1.0 / float(n * n))
    return run_convolution_for_blur(image, mask, compat=compat)


def run_uniform_filtering(
    image: np.ndarray, method: Literal[0, 1, 2, 3] = 0, *, compat: Compat = "original"
) -> np.ndarray:
    """5x5 "uniform" mask blur (``RunUniformFiltering``).

    Args:
        image: (H, W) uint8 gray image.
        method: 0 rectangular, 1 circular (radius 2.5), 2 triangular, 3 pyramidal.
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 blurred image (shifted up-left in ``"original"``, see Compat).

    Compat:
        ``"original"`` shifts the output up-left by half the mask size and skips the last row
        and column of windows (see :func:`run_convolution_for_blur`). The
        pyramidal mask (method 3) has the last row ``0 0 1 2 0`` (not symmetric) and weights that
        sum to 27, divided by 25.

        ``"fixed"`` stores the result at the window center and computes every window that fits;
        its pyramidal mask has the last row ``0 0 1 0 0`` (symmetric, weights sum to 25).
    """
    check_compat(compat)
    if method not in (0, 1, 2, 3):
        # The original would convolve with an uninitialized mask.
        raise ValueError(f"method must be 0..3, got {method}")
    weights, div = _PYRAMIDAL_FIXED if method == 3 and compat == "fixed" else _UNIFORM_MASKS[method]
    mask = (np.array(weights, np.float64) / div).reshape(5, 5)
    return run_convolution_for_blur(image, mask, compat=compat)


def _bartlett_mask(mask_1d: list[float]) -> np.ndarray:
    """Outer product of ``mask_1d`` normalized by its running float64 sum (original order)."""
    n = len(mask_1d)
    mask = np.zeros((n, n), np.float64)
    total = 0.0
    for i in range(n):
        for j in range(n):
            mask[i, j] = mask_1d[i] * mask_1d[j]
            total += mask[i, j]
    return mask / total


def run_bartlett_filtering(
    image: np.ndarray, method: Literal[0, 1] = MASK_SIZE_3, *, compat: Compat = "original"
) -> np.ndarray:
    """Bartlett (triangle) mask blur (``RunBartlettFiltering``).

    Args:
        image: (H, W) uint8 gray image.
        method: ``MASK_SIZE_3`` (0, 1-2-1 mask) or ``MASK_SIZE_5`` (1, 1-2-3-2-1 mask).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 blurred image (shifted up-left in ``"original"``, see Compat).

    Compat:
        ``"original"`` shifts the output up-left by half the mask size and skips the last row
        and column of windows (see :func:`run_convolution_for_blur`).

        ``"fixed"`` stores the result at the window center and computes every window that fits.
    """
    check_compat(compat)
    if method == MASK_SIZE_3:
        mask = _bartlett_mask([1.0, 2.0, 1.0])
    elif method == MASK_SIZE_5:
        mask = _bartlett_mask([1.0, 2.0, 3.0, 2.0, 1.0])
    else:
        # The original would use a 0x0 mask and write an all-zero image.
        raise ValueError(f"method must be 0 or 1, got {method}")
    return run_convolution_for_blur(image, mask, compat=compat)


@njit(cache=True)
def _k_fast_blur(image, out):
    """``RunBlurring``: column sums slid along each row, ``(sum - center) >> 3``."""
    height, width = image.shape
    for y in range(1, height - 1):
        a0 = np.int32(image[y - 1, 0]) + np.int32(image[y, 0]) + np.int32(image[y + 1, 0])
        a1 = np.int32(image[y - 1, 1]) + np.int32(image[y, 1]) + np.int32(image[y + 1, 1])
        for x in range(1, width - 1):
            a2 = np.int32(image[y - 1, x + 1]) + np.int32(image[y, x + 1]) + np.int32(image[y + 1, x + 1])
            out[y, x] = (a0 + a1 + a2 - np.int32(image[y, x])) >> 3  # <= 255, no wrap
            a0 = a1
            a1 = a2


def run_fast_3by3_blurring(image: np.ndarray) -> np.ndarray:
    """Fast integer 3x3 blur (``RunFast3by3Blurring`` -> ``RunBlurring``).

    Each interior pixel becomes the sum of its 8 neighbors divided by 8 (``>> 3``); the
    center pixel is excluded. The one-pixel border is 0.

    Args:
        image: (H, W) uint8 gray image, H >= 2 and W >= 2 when H > 2 (smaller sizes make
            the original's unsigned loop counters wrap around and crash).

    Returns:
        (H, W) uint8 blurred image.
    """
    image = as_gray(image)
    h, w = image.shape
    if h < 2 or (h > 2 and w < 2):
        raise ValueError(f"image too small for RunBlurring: {w}x{h}")
    out = np.zeros(image.shape, np.uint8)
    _k_fast_blur(image, out)
    return out

"""3x3 mask sharpening, high-boost and unsharp filtering (port of ``ImageSharpening``).

Entry points, one per driver case:

* :func:`make_sharpening_image` - six fixed 3x3 sharpening kernels.
* :func:`run_high_boost_filtering` - 3x3 high-boost mask with ``ALPHA_VAL``.
* :func:`run_unsharpening_filtering` - original minus box blur
  (:func:`dip_algo.filtering.image_blurring.make_blurring_image`, as the original reuses
  ``ImageBlurring``).

``RunConvolutionForSharpen`` is the same code as ``RunConvolutionForBlur`` and is
shared with :mod:`dip_algo.filtering.image_blurring` (Numba, float64). Original quirks reproduced
on purpose:

* The convolution output is shifted up-left and its last row/column of windows is
  skipped; unwritten pixels stay 0 (see :mod:`dip_algo.filtering.image_blurring`).
* High-boost: the weight ``(9 * alpha - 1) / 9`` is written to ``mask[8]`` (bottom-right
  corner) instead of the center ``mask[4]``, so the mask is ``-alpha/9`` everywhere
  except the bottom-right entry.
* With ``ENHANCE_RESULT`` every pixel, including the unwritten zero border, gets +128
  with saturation at 255. For the unsharp filter the subtraction is clamped at 0 first,
  so the result is always in [128, 255].
* Unsharp: the pixels the blur did not write are 0 in the zero-initialized temporary
  buffer, so there the "difference" is the original pixel itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .._c import Compat, as_gray, check_compat
from .image_blurring import MASK_SIZE_3, make_blurring_image, run_convolution_for_blur


@dataclass
class ImageSharpeningConfig:
    """Parameters of ``ImageSharpeningConfig.h``.

    Attributes:
        ALPHA_VAL: High-boost factor: 1 = high-pass filtering, above 1 = high-boost
            filtering; edges get sharper as the value grows (header comment).
        ENHANCE_RESULT: 1 = add 128 to the high-boost and unsharp results to make them
            easier to see (header comment), saturated at 255 (from code).
    """

    ALPHA_VAL: float = 1.5
    ENHANCE_RESULT: Literal[0, 1] = 1


_SHARPEN_MASKS = (
    [1.0, -2.0, 1.0, -2.0, 5.0, -2.0, 1.0, -2.0, 1.0],
    [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0],
    [-1.0, -1.0, -1.0, -1.0, 9.0, -1.0, -1.0, -1.0, -1.0],
    [1.0, 1.0, 1.0, 1.0, -7.0, 1.0, 1.0, 1.0, 1.0],
    [0.0, -1.0 / 6.0, 0.0, -1.0 / 6.0, 10.0 / 6.0, -1.0 / 6.0, 0.0, -1.0 / 6.0, 0.0],
    [0.0, -1.0 / 4.0, 0.0, -1.0 / 4.0, 8.0 / 4.0, -1.0 / 4.0, 0.0, -1.0 / 4.0, 0.0],
)


def _enhance(img: np.ndarray) -> np.ndarray:
    """``SAT_UCHAR(resultImage[i] + 128)`` for every pixel."""
    return np.minimum(img.astype(np.int32) + 128, 255).astype(np.uint8)


def _outside_windows(shape: tuple[int, int], n: int) -> np.ndarray:
    """True where an n x n window centered on the pixel does not fit in the image."""
    h, w = shape
    outside = np.ones(shape, bool)
    outside[n // 2: h - n // 2, n // 2: w - n // 2] = h < n or w < n
    return outside


def make_sharpening_image(
    image: np.ndarray, method: Literal[0, 1, 2, 3, 4, 5] = 0, *, compat: Compat = "original"
) -> np.ndarray:
    """Sharpen with one of six 3x3 kernels (``MakeSharpeningImage``).

    Args:
        image: (H, W) uint8 gray image.
        method: Kernel index 0..5 (0: 1/-2/5 kernel, 1: 4-neighbor Laplacian + 5,
            2: 8-neighbor + 9, 3: contrast kernel with -7 center, 4 and 5: softened
            4-neighbor kernels divided by 6 and 4).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 sharpened image (shifted up-left in ``"original"``, unwritten pixels 0).

    Compat:
        ``"original"`` shifts the output up-left by one pixel and skips the last row and column
        of windows (see :func:`dip_algo.filtering.image_blurring.run_convolution_for_blur`).

        ``"fixed"`` stores the result at the window center and computes every window that fits.
    """
    check_compat(compat)
    if method not in range(6):
        # The original would convolve with an uninitialized mask.
        raise ValueError(f"method must be 0..5, got {method}")
    mask = np.array(_SHARPEN_MASKS[method], np.float64).reshape(3, 3)
    return run_convolution_for_blur(image, mask, compat=compat)


def run_high_boost_filtering(
    image: np.ndarray, config: ImageSharpeningConfig | None = None, *, compat: Compat = "original"
) -> np.ndarray:
    """3x3 high-boost filtering (``RunHighBoostFiltering``).

    Args:
        image: (H, W) uint8 gray image.
        config: Parameters (``ALPHA_VAL``, ``ENHANCE_RESULT``).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        (H, W) uint8 filtered image (+128 if ``ENHANCE_RESULT``).

    Compat:
        ``"original"`` puts the weight ``(9 * alpha - 1) / 9`` at the bottom-right of the mask
        (all other weights ``-alpha / 9``), shifts the output up-left by one pixel, skips the
        last row and column of windows and adds 128 to every pixel, also to the border it did
        not compute.

        ``"fixed"`` uses the high-boost mask ``A * f - (3x3 mean of f)``: ``(9 * alpha - 1) / 9``
        at the center and ``-1 / 9`` elsewhere. It stores the result at the window center,
        computes every window that fits and adds 128 only where it computed; the one-pixel
        border stays 0. The other weights differ from the original only when ``alpha != 1``.
    """
    check_compat(compat)
    cfg = config or ImageSharpeningConfig()
    alpha = float(cfg.ALPHA_VAL)
    weight = 9.0
    if compat == "fixed":
        # A * f - mean: (9A - 1) / 9 at the center, -1/9 elsewhere.
        mask = np.full(9, -1.0 / weight)
        mask[4] = (weight * alpha - 1.0) / weight
    else:
        mask = np.full(9, -alpha / weight)
        # Original quirk: the boosted weight goes to mask[8], not to the center mask[4].
        mask[8] = (weight * alpha - 1.0) / weight
    out = run_convolution_for_blur(image, mask.reshape(3, 3), compat=compat)
    if cfg.ENHANCE_RESULT:
        enhanced = _enhance(out)
        if compat == "fixed":
            enhanced[_outside_windows(out.shape, 3)] = 0
        out = enhanced
    return out


def make_subtraction_image(image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
    """``MakeSubtractionImage``: ``image1 - image2`` clamped to [0, 255].

    Args:
        image1: (H, W) uint8 image.
        image2: (H, W) uint8 image of the same shape.

    Returns:
        (H, W) uint8 difference.
    """
    image1 = as_gray(image1, "image1")
    image2 = as_gray(image2, "image2")
    if image1.shape != image2.shape:
        raise ValueError(f"shape mismatch: {image1.shape} vs {image2.shape}")
    return np.clip(image1.astype(np.int32) - image2, 0, 255).astype(np.uint8)


def run_unsharpening_filtering(
    image: np.ndarray, method: Literal[0, 1, 2] = MASK_SIZE_3, config: ImageSharpeningConfig | None = None,
    *, compat: Compat = "original"
) -> tuple[np.ndarray, np.ndarray]:
    """Unsharp filtering: original minus n x n box blur (``RunUnSharpeningFiltering``).

    Args:
        image: (H, W) uint8 gray image.
        method: Blur mask size selector, 0 = 3x3, 1 = 5x5, 2 = 7x7.
        config: Parameters (``ENHANCE_RESULT``).
        compat: ``"original"`` (default, behavior of the original) or ``"fixed"`` (corrected
            behavior, see Compat).

    Returns:
        ``(temp_image, result_image)``: the blurred image written to the original's
        ``tempImage`` buffer and the (H, W) uint8 unsharp result (+128 if
        ``ENHANCE_RESULT``).

    Compat:
        ``"original"`` subtracts the box blur of ``"original"`` (shifted up-left, see
        :func:`dip_algo.filtering.image_blurring.make_blurring_image`); where the blur was not
        computed it subtracts 0, and it adds 128 to every pixel.

        ``"fixed"`` subtracts the centered blur of ``compat="fixed"`` and adds 128 only where
        the blur was computed; the border where the n x n window does not fit is 0 in both
        outputs.
    """
    check_compat(compat)
    cfg = config or ImageSharpeningConfig()
    image = as_gray(image)
    temp = make_blurring_image(image, method, compat=compat)
    out = make_subtraction_image(image, temp)
    if cfg.ENHANCE_RESULT:
        out = _enhance(out)
    if compat == "fixed":
        out[_outside_windows(out.shape, (3, 5, 7)[method])] = 0  # method was checked by the blur
    return temp, out

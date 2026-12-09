"""Image quality measures between two gray images (port of ``ImageQualityAssessment``, cases 1-7).

Every ``assess_*`` function takes two uint8 gray images of the same shape (H, W) and returns the
score the original computes, as the original's C ``float`` (float32):

  1 :func:`assess_quality_using_psnr`, 2 :func:`assess_quality_using_mse`,
  3 :func:`assess_quality_using_rmse`, 4 :func:`assess_quality_using_ncc`,
  5 :func:`assess_quality_using_zncc`,
  6 :func:`assess_quality_using_mse_based_on_normalized_multi_features`,
  7 :func:`assess_quality_using_mad`, :func:`assess_quality_using_sad`,
  :func:`assess_quality_using_ssd`

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package; pass the already reduced images.

The driver compares the half-size image with its 5x5 Gaussian
(:func:`dip_algo.filtering.noise_removal.run_5by5_gaussian_filtering`) and draws the score on a copy of the input; the drawing is not ported. SSIM (cases 8, 9) is in :mod:`dip_algo.metrics.ssim`,
the histogram distances (case 10) in :mod:`dip_algo.metrics.histogram_distance`.

Conversion: Numba loops in the original's precision and summation order (float32 sums are order
dependent; no fastmath). No OpenCV.

Original behavior reproduced on purpose:

* The minimum search of the normalization is the ``else`` branch of the maximum search, so a value
  that raises the maximum is never a minimum. A constant image keeps the initial minimum 10000
  and becomes 255 everywhere.
* Float32 sums over many pixels lose precision (NCC and ZNCC differ in the last digits).

Difference from the original: the 1-pixel border of the edge map of case 6 is never written
(uninitialized heap memory enters the score); the port uses 0.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32


def _pair(image1, image2):
    a, b = as_gray(image1, "image1"), as_gray(image2, "image2")
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"image1 and image2 must have the same non-empty shape, got {a.shape} and {b.shape}")
    return a, b


@njit(cache=True, error_model="numpy")
def _k_psnr(a, b):
    size = F32(a.size)
    mse = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            d = F32(b[y, x]) - F32(a[y, x])
            mse += (d * d) / size
    if mse == 0:
        return F32(50.0)
    return F32(10.0) * F32(math.log10(F32(65025.0) / mse))


def assess_quality_using_psnr(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Peak signal-to-noise ratio in dB (``AssessQualityUsingPSNR``, case 1).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        PSNR (higher is more similar); 50 for identical images.
    """
    return F32(_k_psnr(*_pair(image1, image2)))


@njit(cache=True)
def _k_sq_sum(a, b):
    s = 0
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            d = np.int32(a[y, x]) - np.int32(b[y, x])
            s += d * d
    return s


def assess_quality_using_mse(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Mean squared error (``AssessQualityUsingMSE``, case 2).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        MSE (lower is more similar).
    """
    a, b = _pair(image1, image2)
    return F32(_k_sq_sum(a, b) / a.size)


def assess_quality_using_rmse(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Root mean squared error (``AssessQualityUsingRMSE``, case 3).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        RMSE (lower is more similar).
    """
    return np.sqrt(assess_quality_using_mse(image1, image2))


@njit(cache=True)
def _mean_sigma(a):
    n = F32(a.size)
    s = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            s += F32(a[y, x])
    avg = s / n
    s2 = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            d = F32(a[y, x]) - avg
            s2 += d * d
    return avg, F32(math.sqrt(s2 / n))


@njit(cache=True)
def _k_ncc(a, b):
    avg1, sigma1 = _mean_sigma(a)
    avg2, sigma2 = _mean_sigma(b)
    s = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            s += F32(a[y, x]) * F32(b[y, x])
    if sigma1 == 0 or sigma2 == 0:
        return F32(0.0)
    return abs((s / F32(a.size) - avg1 * avg2) / (sigma1 * sigma2))


def assess_quality_using_ncc(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Absolute normalized cross correlation (``AssessQualityUsingNCC``, case 4).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        NCC (closer to 1 is more similar); 0 if either image is constant.
    """
    return F32(_k_ncc(*_pair(image1, image2)))


@njit(cache=True, error_model="numpy")
def _k_zncc(a, b):
    s1 = 0
    s2 = 0
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            s1 += a[y, x]
            s2 += b[y, x]
    m1 = F32(s1) / F32(a.size)
    m2 = F32(s2) / F32(a.size)
    cov = F32(0.0)
    v1 = F32(0.0)
    v2 = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            d1 = F32(a[y, x]) - m1
            d2 = F32(b[y, x]) - m2
            cov += d1 * d2
            v1 += d1 * d1
            v2 += d2 * d2
    if v1 == 0 or v2 == 0:
        return F32(0.0)
    return cov * F32(-1.0) / F32(math.sqrt(v1 * v2))


def assess_quality_using_zncc(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Negated zero-mean normalized cross correlation (``AssessQualityUsingZNCC``, case 5).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        ZNCC (closer to -1 is more similar); 0 if either image is constant.
    """
    return F32(_k_zncc(*_pair(image1, image2)))


@njit(cache=True, error_model="numpy")
def _normalize(src, band, dst):
    """Stretch ``src`` (float32) to 0..255 by the range found outside a ``band`` wide border."""
    h, w = src.shape
    lo = F32(10000.0)
    hi = F32(-10000.0)
    for y in range(band, h - band):
        for x in range(band, w - band):
            v = src[y, x]
            if v >= hi:
                hi = v
            elif v < lo:
                lo = v
    norm = F32(255.0) / (hi - lo)  # hi == lo is impossible: |values| < 10000
    for y in range(h):
        for x in range(w):
            r = (src[y, x] - lo) * norm
            dst[y, x] = np.uint8(min(max(int(r), 0), 255))


@njit(cache=True)
def _k_sobel(src, edge):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            a = np.int32(src[y - 1, x - 1])
            c = np.int32(src[y - 1, x + 1])
            g = np.int32(src[y + 1, x - 1])
            i = np.int32(src[y + 1, x + 1])
            dx = F32(c + 2 * np.int32(src[y, x + 1]) + i - a - 2 * np.int32(src[y, x - 1]) - g)
            dy = F32(g + 2 * np.int32(src[y + 1, x]) + i - a - 2 * np.int32(src[y - 1, x]) - c)
            edge[y, x] = F32(math.sqrt(dx * dx + dy * dy))


def make_normalized_intensity_map(image: np.ndarray) -> np.ndarray:
    """Gray levels stretched to 0..255 (``MakeNormalizedIntensityMap``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W).
    """
    src = as_gray(image)
    dst = np.empty(src.shape, np.uint8)
    _normalize(src.astype(F32), 0, dst)
    return dst


def make_normalized_sobel_edge_map(image: np.ndarray) -> np.ndarray:
    """Sobel magnitude stretched to 0..255 (``MakeNormalizedSobelEdgeMap``).

    The magnitude of border pixels counts as 0 (uninitialized in the original).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W).
    """
    src = as_gray(image)
    edge = np.zeros(src.shape, F32)
    _k_sobel(src, edge)
    dst = np.empty(src.shape, np.uint8)
    _normalize(edge, 1, dst)
    return dst


def assess_quality_using_mse_based_on_normalized_multi_features(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Sum of the mean squared errors of the normalized gray levels and of the normalized Sobel
    magnitudes (``AssessQualityUsingMSEBasedOnNormalizedMultiFeatures``, case 6).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        The score (lower is more similar).
    """
    a, b = _pair(image1, image2)
    s = _k_sq_sum(make_normalized_intensity_map(a), make_normalized_intensity_map(b))
    s += _k_sq_sum(make_normalized_sobel_edge_map(a), make_normalized_sobel_edge_map(b))
    return F32(s / a.size)


@njit(cache=True)
def _k_sad(a, b):
    s = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            s += abs(F32(a[y, x]) - F32(b[y, x]))
    return s


@njit(cache=True)
def _k_ssd(a, b):
    s = F32(0.0)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            d = F32(a[y, x]) - F32(b[y, x])
            s += d * d
    return s


def assess_quality_using_mad(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Mean of absolute differences (``AssessQualityUsingMAD``, case 7).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        MAD (lower is more similar).
    """
    a, b = _pair(image1, image2)
    return F32(_k_sad(a, b)) / F32(a.size)


def assess_quality_using_sad(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Sum of absolute differences, a float32 sum (``AssessQualityUsingSAD``, case 7).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        SAD (lower is more similar).
    """
    return F32(_k_sad(*_pair(image1, image2)))


def assess_quality_using_ssd(image1: np.ndarray, image2: np.ndarray) -> np.float32:
    """Sum of squared differences, a float32 sum (``AssessQualityUsingSSD``, case 7).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).

    Returns:
        SSD (lower is more similar).
    """
    return F32(_k_ssd(*_pair(image1, image2)))

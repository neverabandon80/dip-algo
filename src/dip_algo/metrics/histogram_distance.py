"""Distances between the gray histograms of two images (port of ``ImageQualityAssessment``, case 10).

License note: derived from ``Histogram.cpp`` of OpenVisionLibrary (Prashant Iyengar, pi19404/m19404),
Apache-2.0.

Self-contained module: no other dip_algo module imports it.

Entry point: :func:`assess_quality_using_various_histogram_distance_method` (driver case
``IMAGE_QUALITY_ASSESSMENT:10``, which calls all seven methods).

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package; pass the already reduced images.

Conversion: a Numba loop over the 256 bins in ``double``, in the original's order. No OpenCV
(``cv2.compareHist`` uses ``float`` histograms and other scales).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

_DBL_EPSILON = 2.220446049250313e-16


@dataclass
class HistogramDistanceConfig:
    """Scale factors of ``ImageQualityAssessmentConfig.h``.

    Attributes:
        L1_NORM_SCALE_FACTOR: Factor applied to the L1 distance (header comment).
        L2_NORM_SCALE_FACTOR: Factor applied to the L2 distance (header comment).
        CHI_SQUARED_SCALE_FACTOR: Factor applied to the chi-squared distance (header comment).
        BHATTACHARYYA_SCALE_FACTOR: Factor applied to the Bhattacharyya distance (header
            comment).
    """

    L1_NORM_SCALE_FACTOR: int = 1000
    L2_NORM_SCALE_FACTOR: int = 1000000
    CHI_SQUARED_SCALE_FACTOR: int = 10
    BHATTACHARYYA_SCALE_FACTOR: int = 10


@njit(cache=True)
def _histogram(img):
    counts = np.zeros(256, np.int64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            counts[img[y, x]] += 1
    return counts / float(img.size)


@njit(cache=True)
def _distance(h1, h2, method):
    result = 0.0
    if method == 1:  # L1
        for i in range(256):
            d = abs(h1[i] - h2[i])
            if d > _DBL_EPSILON:
                result += d
        return result / 256.0
    if method == 2:  # L2
        for i in range(256):
            d = (h1[i] - h2[i]) * (h1[i] - h2[i])
            if d > _DBL_EPSILON:
                result += d
        return result / 256.0
    if method == 3:  # chi-squared
        for i in range(256):
            d = h1[i] - h2[i]
            if h1[i] > _DBL_EPSILON:
                result += (d * d) / h1[i]
        return result
    if method == 4:  # intersection
        for i in range(256):
            result += min(h1[i], h2[i])
        return result
    s1 = s2 = 0.0
    if method == 5:  # correlation
        s11 = s12 = s22 = 0.0
        for i in range(256):
            s12 += h1[i] * h2[i]
            s1 += h1[i]
            s11 += h1[i] * h1[i]
            s2 += h2[i]
            s22 += h2[i] * h2[i]
        s1 /= 256.0
        s2 /= 256.0
        num = s12 - 256.0 * s1 * s2
        denom = (s11 - s1 * s1 * 256.0) * (s22 - s2 * s2 * 256.0)
        return num / math.sqrt(denom) if abs(denom) > _DBL_EPSILON else 1.0
    for i in range(256):  # Bhattacharyya
        result += math.sqrt(h1[i] * h2[i])
        s1 += h1[i]
        s2 += h2[i]
    s1 *= s2
    s1 = 1.0 / math.sqrt(s1) if abs(s1) > _DBL_EPSILON else 1.0
    if method == 6:
        return math.sqrt(max(1.0 - result * s1, 0.0))
    return result * s1


def assess_quality_using_various_histogram_distance_method(
        image1: np.ndarray, image2: np.ndarray, comparison_method: Literal[1, 2, 3, 4, 5, 6, 7],
        config: HistogramDistanceConfig | None = None) -> float:
    """Distance of the normalized histograms
    (``AssessQualityUsingVariousHistogramDistanceMethod``, case 10).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).
        comparison_method: 1 = L1 norm, 2 = L2 norm, 3 = chi-squared, 6 = Bhattacharyya distance
            (0 is most similar, multiplied by the scale factors), 4 = intersection,
            5 = correlation, 7 = Bhattacharyya coefficient (1 is most similar).
        config: Scale factors.

    Returns:
        The distance.
    """
    if comparison_method not in (1, 2, 3, 4, 5, 6, 7):
        raise ValueError("comparison_method must be 1..7")
    a, b = as_gray(image1, "image1"), as_gray(image2, "image2")
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"image1 and image2 must have the same non-empty shape, got {a.shape} and {b.shape}")
    cfg = config or HistogramDistanceConfig()
    factor = {1: cfg.L1_NORM_SCALE_FACTOR, 2: cfg.L2_NORM_SCALE_FACTOR, 3: cfg.CHI_SQUARED_SCALE_FACTOR,
              6: cfg.BHATTACHARYYA_SCALE_FACTOR}.get(comparison_method, 1)
    return float(_distance(_histogram(a), _histogram(b), int(comparison_method)) * factor)

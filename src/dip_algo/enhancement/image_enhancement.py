"""Histogram, point-operation and lighting-compensation enhancement (port of ``ImageEnhancement``).

License notes: :func:`run_histogram_normalization_ver1` is derived from CxImage 6.0 (Davide
Pizzolato, ``ximahist.cpp``), CxImage License (zlib-style, permissive); this is an altered version.
:func:`run_histogram_expansion`, :func:`run_histogram_smoothing_using_gaussian_weighted_mask`
and :func:`run_histogram_smoothing_using_local_arithmetic_averaging` are derived from the
Fourier Image Processing and Analysis Library 0.8 (M. Emre Celebi, ``expand_histo.c``,
``histogram.c``), GPL-2.0-or-later.

This module is self-contained: no other dip_algo module imports it. The parts of the
original class with other origins are in :mod:`dip_algo.enhancement.image_enhancement_ipol` and
:mod:`dip_algo.enhancement.multi_scale_retinex` (and :mod:`dip_algo.enhancement.clahe`,
:mod:`dip_algo.enhancement.localized_contrast`); some cases of the original are not included.

Entry points (driver cases ``IMAGE_ENHANCEMENT:<N>``; uint8 gray (H, W) -> new uint8 (H, W)
unless noted):

* 3 :func:`run_histogram_normalization_ver1`, 4 :func:`run_histogram_normalization_ver2`,
  5 :func:`run_histogram_equalization`, 7 :func:`run_histogram_hyperbolization`,
  8 :func:`run_histogram_expansion`, 9 :func:`run_image_sharpening_using_spatial_mask`,
  10 :func:`run_histogram_stretching`, 11 :func:`run_histogram_stretching_using_end_in_search`,
  12 :func:`run_histogram_specification`, 13 :func:`run_log_transformation`,
  14 :func:`run_power_law_transformation`, 15 :func:`run_gamma_correction`,
  16 :func:`run_histogram_smoothing_using_gaussian_weighted_mask`,
  17 :func:`run_histogram_smoothing_using_local_arithmetic_averaging`,
  20 :func:`make_negative_image`, 31 :func:`run_auto_contrast`.
* BGR (H, W, 3): 18 :func:`run_lighting_compensation_using_reference_white`,
  19 :func:`run_adaptive_lighting_compenstation`.

Conversion: Numba loops mirroring the C code and its floating-point types and operation
order (no fastmath, IEEE division). The original calls no OpenCV processing function.
Code-shape change that keeps every value identical: point operations the original evaluates
for every pixel (stretching, log, power law, gamma, auto contrast, the per-channel gains of
18 and 19) are evaluated once per gray level and applied as a 256-entry table.

Original behavior reproduced on purpose:

* Normalization ver. 1 maps to 0..254 inside the bounds (``(255 - 1) * ...``) and leaves the
  destination buffer untouched (0 here) when both bounds coincide.
* The two histogram-smoothing functions equalize with the cdf of the smoothed histogram;
  the outermost bins of the smoothed histogram are never written (0), and the original
  ``Round`` truncates (it compares ``x - x`` with 0.5).
* Histogram specification uses the image's own histogram as the desired one (rounded vs
  truncated cumulative sums).
* Adaptive lighting compensation stores ``SAT_UCHAR(float expression)`` into a (signed) ``char``:
  values above 255 become 127, the result of GCC's constant folding of ``(char)255.0f`` (platform
  dependent; 255 was intended).
* Divisions by zero on constant or black images (10, 11, 13, 31, 4, 19) give inf/NaN, which
  convert to 0 (GCC, x86-64).

Differences from the original:

* Reference white: with fewer than 100 reference-white pixels the original frees its buffer,
  keeps using it and frees it again (crash); the port raises ``ValueError``.
* Adaptive lighting compensation: black pixels (R+G+B = 0) leave the original's ``malloc``'ed
  maps unwritten; they are defined as 0 here (counted as black, as the code intends).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32
_CHAR_255 = 127  # (char)255.0f as constant-folded by the reference build (GCC)


@dataclass
class ImageEnhancementConfig:
    """Parameters of ``ImageEnhancementConfig.h`` used by this module. Only the defaults are
    verified against the original.

    Attributes:
        NORM_FACTOR: Offset added to the gray value by normalization ver. 2 (from code).
        C_VAL: Constant of histogram hyperbolization (header comment: range [0, 1] in the
            paper). Must not be 0 (from code: divisor).
        SHARPENING_MASK_TYPE: 3x3 sharpening mask (header comment: 1 to 3; from code:
            1 4-neighbor, 2 1/-2/5 mask, 3 8-neighbor).
        LOW_PERCENTAGE: Percentage of pixels below the lower end-in threshold (from code).
        HIGH_PERCENTAGE: Percentage of pixels above the upper end-in threshold (from code).
        GAMMA_VALUE_POWER_LAW: Exponent of the power-law transformation (from code).
        GAMMA_VALUE_CORRECTION: Gamma; the exponent is its inverse (header; from code).
        SIGMA_STD_DEV: Standard deviation of the Gaussian histogram mask (header comment).
        LOCAL_MASK_SIZE: Size of the averaging histogram mask (header comment). Odd (from
            code: the sum always has ``2 * (size // 2) + 1`` terms).
        PERCENT_CLIP: Percentage of pixels clipped at each end by histogram expansion
            (from code: [0, 50]).
        REFERENCE_WHITE_THRESHOLD: Minimum number of reference-white pixels (constant in the
            function, from code).
        REFERENCE_WHITE_TOP_PERCENT: Fraction of the luma range that counts as reference
            white (constant in the function, from code; source comment: about 0.3 by day, 0.65 at
            night, 0.05 in the paper).
        MIN_SCALE_FACTOR: Lower bound of the adaptive lighting gains (constant in the
            function, from the paper according to the source comment).
        MAX_SCALE_FACTOR: Upper bound of the adaptive lighting gains (constant in the function, from code).
    """

    NORM_FACTOR: int = 50
    C_VAL: float = 0.2
    SHARPENING_MASK_TYPE: Literal[1, 2, 3] = 1
    LOW_PERCENTAGE: int = 3
    HIGH_PERCENTAGE: int = 3
    GAMMA_VALUE_POWER_LAW: float = 2.5
    GAMMA_VALUE_CORRECTION: float = 0.2
    SIGMA_STD_DEV: float = 1.2
    LOCAL_MASK_SIZE: int = 3
    PERCENT_CLIP: float = 2.0
    REFERENCE_WHITE_THRESHOLD: int = 100
    REFERENCE_WHITE_TOP_PERCENT: float = 0.6
    MIN_SCALE_FACTOR: float = 0.8
    MAX_SCALE_FACTOR: float = 1.2


# ------------------------------------------------------------------ C conversions and tables
@njit(cache=True)
def _f2i32(x):
    """C ``(int)x`` as ``cvttss2si``/``cvttsd2si`` (NaN, out of range -> INT_MIN)."""
    if x > -2147483649.0 and x < 2147483648.0:
        return np.int64(int(x))
    return np.int64(-2147483648)


@njit(cache=True)
def _sat_i(v):
    """``SAT_UCHAR(v)`` of an ``int``."""
    return np.uint8(0) if v < 0 else np.uint8(255) if v > 255 else np.uint8(v)


@njit(cache=True)
def _f2u8(x):
    """C ``(unsigned char)x`` of a float/double."""
    return np.uint8(_f2i32(x) & 0xFF)


@njit(cache=True)
def _hist(src):
    hist = np.zeros(256, np.int64)
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            hist[src[y, x]] += 1
    return hist


@njit(cache=True)
def _apply_lut(src, lut):
    h, w = src.shape
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = lut[src[y, x]]
    return out


@njit(cache=True)
def _min_max(src):
    h, w = src.shape
    lo, hi = src[0, 0], src[0, 0]
    for y in range(h):
        for x in range(w):
            v = src[y, x]
            lo = min(lo, v)
            hi = max(hi, v)
    return np.int64(lo), np.int64(hi)


def _gray(image) -> np.ndarray:
    src = as_gray(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    return src


# ------------------------------------------------------------------ case 3, 4 normalization
@njit(cache=True)
def _bounds(hist, threshold):
    low, acc = 0, 0
    while low < 255:
        acc += hist[low]
        if acc > threshold:
            break
        low += 1
    high, acc = 255, 0
    while high != 0:
        acc += hist[high]
        if acc > threshold:
            break
        high -= 1
    return low, high


@njit(cache=True)
def _lut_norm1(hist, size):
    lut = np.zeros(256, np.uint8)
    low, high = _bounds(hist, size // 100)
    if low == high:
        low, high = _bounds(hist, 0)
    if low == high:
        return lut
    for i in range(256):
        if i < low:
            lut[i] = 0
        elif i > high:
            lut[i] = 255
        else:
            lut[i] = np.uint8(254 * (i - low) // (high - low))
    return lut


def run_histogram_normalization_ver1(image: np.ndarray) -> np.ndarray:
    """Stretch between the 1 % histogram levels (``RunHistogramNormalizationVer1``, case 3).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W): below the lower level 0, above the upper level 255, 0..254 between;
        all zero for a constant image (the original does not write its output).
    """
    src = _gray(image)
    return _apply_lut(src, _lut_norm1(_hist(src), src.size))


@njit(cache=True, error_model="numpy")
def _lut_norm2(hist, norm_factor):
    lo = 0
    while lo < 256 and hist[lo] == 0:
        lo += 1
    hi = 255
    while hi >= 0 and hist[hi] == 0:
        hi -= 1
    ratio = F32(F32(hi - lo) / F32(128.0))
    lut = np.empty(256, np.uint8)
    for v in range(256):
        lut[v] = _sat_i(_f2i32(F32(F32(v + norm_factor) / ratio)))
    return lut


def run_histogram_normalization_ver2(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """``(gray + NORM_FACTOR) / ((max - min) / 128)`` (``RunHistogramNormalizationVer2``, case 4).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``NORM_FACTOR``.

    Returns:
        uint8 (H, W), saturated; all zero for a constant image.
    """
    cfg = config or ImageEnhancementConfig()
    src = _gray(image)
    return _apply_lut(src, _lut_norm2(_hist(src), int(cfg.NORM_FACTOR)))


# ------------------------------------------------------------------ case 5, 12 equalization / specification
@njit(cache=True)
def _cum_scaled(hist, size, half):
    scale = F32(F32(255.0) / F32(size))
    out = np.empty(256, np.int64)
    acc = 0
    for i in range(256):
        acc += hist[i]
        v = F32(F32(acc) * scale)
        out[i] = int(np.float64(v) + 0.5) if half else int(v)
    return out


def run_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Global histogram equalization (``RunHistogramEqualization``, case 5).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) equalized image.
    """
    src = _gray(image)
    return _apply_lut(src, _cum_scaled(_hist(src), src.size, True).astype(np.uint8))


@njit(cache=True)
def _lut_spec(a, b):
    lut = np.empty(256, np.uint8)
    for i in range(256):
        best, index = 1000, 0
        for j in range(256):
            d = abs(a[i] - b[j])
            if d < best:
                best, index = d, j
        lut[i] = index
    return lut


def run_histogram_specification(image: np.ndarray) -> np.ndarray:
    """Histogram specification (``RunHistogramSpecification``, case 12).

    Original quirk: the desired histogram is the image's own.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W).
    """
    src = _gray(image)
    hist = _hist(src)
    return _apply_lut(src, _lut_spec(_cum_scaled(hist, src.size, True), _cum_scaled(hist, src.size, False)))


# ------------------------------------------------------------------ case 7 hyperbolization
@njit(cache=True, error_model="numpy")
def _lut_hyper(hist, size, c):
    lut = np.empty(256, np.uint8)
    term = F32(F32(1.0) + F32(F32(1.0) / c))
    k = F32(F32(256.0) * c)
    cdf = F32(0.0)
    for i in range(256):
        p = F32(F32(hist[i]) / F32(size))
        cdf = p if i == 0 else F32(cdf + p)
        lut[i] = _sat_i(_f2i32(F32(k * F32(F32(term ** cdf) - F32(1.0)))))
    return lut


def run_histogram_hyperbolization(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Histogram hyperbolization (``RunHistogramHyperbolization``, case 7).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``C_VAL``.

    Returns:
        uint8 (H, W): ``256 * c * ((1 + 1 / c) ** cdf - 1)``, truncated and saturated.
    """
    cfg = config or ImageEnhancementConfig()
    if cfg.C_VAL == 0:
        raise ValueError("C_VAL must not be 0")
    src = _gray(image)
    return _apply_lut(src, _lut_hyper(_hist(src), src.size, F32(cfg.C_VAL)))


# ------------------------------------------------------------------ case 8 expansion
@njit(cache=True)
def _lut_expand(hist, size, percent):
    threshold = int(size * percent / 100.0 + 0.5)
    lower, upper = 0, 255
    acc = 0
    for i in range(256):
        acc += hist[i]
        if threshold <= acc:
            lower = i
            break
    acc = 0
    for i in range(255, -1, -1):
        acc += hist[i]
        if threshold <= acc:
            upper = i
            break
    lut = np.zeros(256, np.uint8)
    if lower != upper:
        factor = 255 / np.float64(upper - lower)
        lut[upper:] = 255
        for i in range(lower + 1, upper):
            lut[i] = np.uint8(int(factor * (i - lower) + 0.5))
    else:
        lut[lower + 1:] = 255
    return lut


def run_histogram_expansion(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Linear expansion between clipped percentiles (``RunHistogramExpansion``, case 8).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``PERCENT_CLIP`` (0..50; the original only prints a message outside).

    Returns:
        uint8 (H, W); thresholded at the common level when both limits coincide.
    """
    cfg = config or ImageEnhancementConfig()
    if not 0.0 <= cfg.PERCENT_CLIP <= 50.0:
        raise ValueError(f"PERCENT_CLIP must be in [0, 50], got {cfg.PERCENT_CLIP}")
    src = _gray(image)
    return _apply_lut(src, _lut_expand(_hist(src), src.size, float(cfg.PERCENT_CLIP)))


# ------------------------------------------------------------------ case 9 sharpening
@njit(cache=True)
def _k_sharpen(src, kind, out):
    h, w = src.shape
    for y in range(1, h - 1):
        a, b, c, o = src[y - 1], src[y], src[y + 1], out[y]
        if kind == 1:
            for x in range(1, w - 1):
                v = np.int32(5) * np.int32(b[x]) - np.int32(a[x]) - np.int32(b[x - 1]) - np.int32(b[x + 1]) - np.int32(c[x])
                o[x] = np.uint8(min(max(v, 0), 255))
        else:
            corner = 1 if kind == 2 else -1
            edge = -2 if kind == 2 else -1
            center = 5 if kind == 2 else 9
            for x in range(1, w - 1):
                cs = np.int32(a[x - 1]) + np.int32(a[x + 1]) + np.int32(c[x - 1]) + np.int32(c[x + 1])
                es = np.int32(a[x]) + np.int32(b[x - 1]) + np.int32(b[x + 1]) + np.int32(c[x])
                v = corner * cs + edge * es + center * np.int32(b[x])
                o[x] = np.uint8(min(max(v, 0), 255))


def run_image_sharpening_using_spatial_mask(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """3x3 mask sharpening (``RunImageSharpeningUsingSpatialMask``, case 9).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SHARPENING_MASK_TYPE``.

    Returns:
        uint8 (H, W), saturated; the one-pixel border is never written (0).
    """
    cfg = config or ImageEnhancementConfig()
    if cfg.SHARPENING_MASK_TYPE not in (1, 2, 3):
        raise ValueError(f"SHARPENING_MASK_TYPE must be 1, 2 or 3, got {cfg.SHARPENING_MASK_TYPE}")
    src = _gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_sharpen(src, int(cfg.SHARPENING_MASK_TYPE), out)
    return out


# ------------------------------------------------------------------ case 10, 11, 31 stretching
@njit(cache=True, error_model="numpy")
def _lut_stretch(lo, hi):
    mult = F32(F32(255.0) / F32(hi - lo))
    lut = np.empty(256, np.uint8)
    for v in range(256):  # only lo..hi occur in the image
        lut[v] = _f2u8(F32(F32(v - lo) * mult))
    return lut


def run_histogram_stretching(image: np.ndarray) -> np.ndarray:
    """Min/max stretching to 0..255 (``RunHistogramStretching``, case 10).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W); all zero for a constant image.
    """
    src = _gray(image)
    return _apply_lut(src, _lut_stretch(*_min_max(src)))


def run_auto_contrast(image: np.ndarray) -> np.ndarray:
    """Min/max contrast normalization (``RunAutoContrast``, case 31).

    The same arithmetic as :func:`run_histogram_stretching` (the values are already within
    0..255, so the saturation of this version has no effect).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W); all zero for a constant image.
    """
    return run_histogram_stretching(image)


@njit(cache=True, error_model="numpy")
def _lut_end_in(hist, size, low_percent, high_percent):
    low, high = 0, 255
    acc = 0
    for i in range(256):
        acc += hist[i]
        if acc * 100.0 / np.float64(F32(size)) >= low_percent:
            low = i
            break
    acc = 0
    for i in range(255, -1, -1):
        acc += hist[i]
        if acc * 100.0 / np.float64(F32(size)) >= high_percent:
            high = i
            break
    lut = np.zeros(256, np.uint8)
    for i in range(255, high, -1):
        lut[i] = 255
    scale = F32(F32(255.0) / F32(high - low))
    for i in range(low, high + 1):
        lut[i] = _f2u8(F32(F32(i - low) * scale))
    return lut


def run_histogram_stretching_using_end_in_search(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """End-in search stretching (``RunHistogramStretchingUsingEndInSearch``, case 11).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``LOW_PERCENTAGE`` and ``HIGH_PERCENTAGE``.

    Returns:
        uint8 (H, W).
    """
    cfg = config or ImageEnhancementConfig()
    src = _gray(image)
    return _apply_lut(src, _lut_end_in(_hist(src), src.size, int(cfg.LOW_PERCENTAGE), int(cfg.HIGH_PERCENTAGE)))


# ------------------------------------------------------------------ case 13, 14, 15 point operations
@njit(cache=True, error_model="numpy")
def _lut_log(max_v):
    weight = F32(F32(255.0) / np.log(F32(1 + max_v)))
    lut = np.empty(256, np.uint8)
    for v in range(256):  # only 0..max_v occur in the image
        lut[v] = _f2u8(F32(weight * np.log(F32(1 + v))))
    return lut


def run_log_transformation(image: np.ndarray) -> np.ndarray:
    """``255 / log(1 + max) * log(1 + gray)`` (``RunLogTransformation``, case 13).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W); all zero for a black image.
    """
    src = _gray(image)
    return _apply_lut(src, _lut_log(_min_max(src)[1]))


@njit(cache=True)
def _lut_power(gamma):
    weight = F32(F32(255.0) / F32(F32(255.0) ** gamma))
    lut = np.empty(256, np.uint8)
    for v in range(256):
        lut[v] = _f2u8(F32(weight * F32(F32(v) ** gamma)))
    return lut


def run_power_law_transformation(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """``255 * (gray / 255) ** gamma`` in C ``float`` (``RunPowerLawTransformation``, case 14).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``GAMMA_VALUE_POWER_LAW``.

    Returns:
        uint8 (H, W), truncated.
    """
    cfg = config or ImageEnhancementConfig()
    return _apply_lut(_gray(image), _lut_power(F32(cfg.GAMMA_VALUE_POWER_LAW)))


@njit(cache=True, error_model="numpy")
def _lut_gamma(gamma):
    inv = F32(F32(1.0) / gamma)
    lut = np.empty(256, np.uint8)
    for v in range(256):
        p = F32(F32(F32(v) / F32(255.0)) ** inv)
        lut[v] = _sat_i(_f2i32(F32(F32(p * F32(255.0)) + F32(0.5))))
    return lut


def run_gamma_correction(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """``255 * (gray / 255) ** (1 / gamma) + 0.5`` (``RunGammaCorrection``, case 15).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``GAMMA_VALUE_CORRECTION`` (positive).

    Returns:
        uint8 (H, W).
    """
    cfg = config or ImageEnhancementConfig()
    if not cfg.GAMMA_VALUE_CORRECTION > 0:
        raise ValueError("GAMMA_VALUE_CORRECTION must be positive")
    return _apply_lut(_gray(image), _lut_gamma(F32(cfg.GAMMA_VALUE_CORRECTION)))


# ------------------------------------------------------------------ case 16, 17 histogram smoothing
@njit(cache=True)
def _lut_cdf(hist, size):
    lut = np.empty(256, np.uint8)
    cdf = 0.0
    for i in range(256):
        p = hist[i] / np.float64(size)
        cdf = p if i == 0 else cdf + p
        lut[i] = _f2u8(F32(cdf * 255))  # Round() truncates (original quirk)
    return lut


@njit(cache=True)
def _smooth_gauss(hist, sigma):
    center = int(np.ceil(3.0 * sigma))
    n = 1 + 2 * center
    mask = np.empty(n, np.float64)
    term = -1.0 / (2.0 * sigma * sigma)
    total = 0.0
    for k in range(-center, center + 1):
        mask[k + center] = np.exp(k * k * term)
        total += mask[k + center]
    mask /= total
    out = np.zeros(256, np.int64)
    for i in range(center, 256 - center):
        acc = 0.0
        for k in range(-center, center + 1):
            acc += mask[center + k] * hist[i + k]
        out[i] = int(acc + 0.5)
    return out


def run_histogram_smoothing_using_gaussian_weighted_mask(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Equalization with a Gaussian-smoothed histogram
    (``RunHistogramSmoothingUsingGaussianWeightedMask``, case 16).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA_STD_DEV`` (positive).

    Returns:
        uint8 (H, W).
    """
    cfg = config or ImageEnhancementConfig()
    if not cfg.SIGMA_STD_DEV > 0:
        raise ValueError("SIGMA_STD_DEV must be positive")
    src = _gray(image)
    return _apply_lut(src, _lut_cdf(_smooth_gauss(_hist(src), float(cfg.SIGMA_STD_DEV)), src.size))


@njit(cache=True)
def _smooth_mean(hist, mask_size):
    half = mask_size // 2
    out = np.zeros(256, np.int64)
    for i in range(half, 256 - half):
        acc = 0
        for k in range(-half, half + 1):
            acc += hist[i + k]
        out[i] = int(np.float64(acc) / np.float64(mask_size) + 0.5)
    return out


def run_histogram_smoothing_using_local_arithmetic_averaging(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Equalization with a box-smoothed histogram
    (``RunHistogramSmoothingUsingLocalArithmeticAveraging``, case 17).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``LOCAL_MASK_SIZE`` (positive).

    Returns:
        uint8 (H, W).
    """
    cfg = config or ImageEnhancementConfig()
    if cfg.LOCAL_MASK_SIZE < 1:
        raise ValueError("LOCAL_MASK_SIZE must be positive")
    src = _gray(image)
    return _apply_lut(src, _lut_cdf(_smooth_mean(_hist(src), int(cfg.LOCAL_MASK_SIZE)), src.size))


# ------------------------------------------------------------------ case 18, 19 lighting compensation
@njit(cache=True)
def _apply_bgr(src, lut):
    h, w, _ = src.shape
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                out[y, x, c] = lut[c, src[y, x, c]]
    return out


@njit(cache=True, error_model="numpy")
def _lut_gain(gains, saturated):
    lut = np.empty((3, 256), np.uint8)
    for c in range(3):
        for v in range(256):
            g = _f2i32(np.float64(v) * gains[c])
            lut[c, v] = np.uint8(saturated) if g > 255 else _sat_i(g)
    return lut


@njit(cache=True, error_model="numpy")
def _k_reference_white(src, top_percent, threshold):
    h, w, _ = src.shape
    luma = np.empty((h, w), np.float64)
    min_y, max_y = 9999999.0, -999999.0
    for y in range(h):
        for x in range(w):
            r, g, b = np.float64(src[y, x, 2]), np.float64(src[y, x, 1]), np.float64(src[y, x, 0])
            v = 0.257 * r + 0.504 * g + 0.098 * b + 16.0
            luma[y, x] = v
            if v > max_y:
                max_y = v
            if v < min_y:
                min_y = v
    ref = max_y - (max_y - min_y) * top_percent
    n = 0
    for y in range(h):
        for x in range(w):
            if luma[y, x] > ref:
                n += 1
    gains = np.zeros(3)
    if n < threshold:
        return n, gains
    ab = ag = ar = 0.0
    dn = np.float64(n)
    for y in range(h):
        for x in range(w):
            if luma[y, x] > ref:
                ab += src[y, x, 0] / dn
                ag += src[y, x, 1] / dn
                ar += src[y, x, 2] / dn
    gains[0], gains[1], gains[2] = 255.0 / ab, 255.0 / ag, 255.0 / ar
    return n, gains


def run_lighting_compensation_using_reference_white(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Reference-white color compensation (``RunLightingCompensationUsingReferenceWhite``, case 18).

    Each channel is scaled so that its mean over the brightest pixels becomes 255.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Uses ``REFERENCE_WHITE_THRESHOLD`` and ``REFERENCE_WHITE_TOP_PERCENT``.

    Returns:
        uint8 BGR (H, W, 3).

    Raises:
        ValueError: With fewer than ``REFERENCE_WHITE_THRESHOLD`` reference-white pixels.
    """
    cfg = config or ImageEnhancementConfig()
    src = as_bgr(image)
    n, gains = _k_reference_white(src, float(cfg.REFERENCE_WHITE_TOP_PERCENT), int(cfg.REFERENCE_WHITE_THRESHOLD))
    if n < cfg.REFERENCE_WHITE_THRESHOLD:
        raise ValueError(f"only {n} reference-white pixels, {cfg.REFERENCE_WHITE_THRESHOLD} needed")
    return _apply_bgr(src, _lut_gain(gains, 255))


@njit(cache=True, error_model="numpy")
def _k_adaptive_gains(src, min_gain, max_gain):
    h, w, _ = src.shape
    acc = np.zeros(3)
    cnt = np.zeros(3, np.int64)
    total = 0.0
    black = 0
    for y in range(h):
        for x in range(w):
            b, g, r = np.float64(src[y, x, 0]), np.float64(src[y, x, 1]), np.float64(src[y, x, 2])
            s = r + g + b
            if s == 0:
                black += 1
                continue
            nr, ng, nb = r / s, g / s, b / s
            if nr != 0:
                acc[2] += nr
                cnt[2] += 1
            if ng != 0:
                acc[1] += ng
                cnt[1] += 1
            if nb != 0:
                acc[0] += nb
                cnt[0] += 1
            total += max(nr, max(ng, nb)) + min(nr, min(ng, nb))
    c_std = total / (2 * np.float64(h * w - black))
    gains = np.empty(3)
    for c in range(3):
        v = c_std / (acc[c] / np.float64(cnt[c]))
        if v < min_gain:
            v = min_gain
        if v > max_gain:
            v = max_gain
        gains[c] = v
    return gains


def run_adaptive_lighting_compenstation(image: np.ndarray, config: ImageEnhancementConfig | None = None) -> np.ndarray:
    """Adaptive lighting compensation on normalized RGB (``RunAdaptiveLightingCompenstation``, case 19).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Uses ``MIN_SCALE_FACTOR`` and ``MAX_SCALE_FACTOR``.

    Returns:
        uint8 BGR (H, W, 3).
    """
    cfg = config or ImageEnhancementConfig()
    src = as_bgr(image)
    gains = _k_adaptive_gains(src, float(cfg.MIN_SCALE_FACTOR), float(cfg.MAX_SCALE_FACTOR))
    return _apply_bgr(src, _lut_gain(gains, _CHAR_255))


# ------------------------------------------------------------------ case 20 negative
def make_negative_image(image: np.ndarray) -> np.ndarray:
    """``255 - gray`` (``MakeNegativeImage``, case 20).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W).
    """
    return np.uint8(255) - _gray(image)

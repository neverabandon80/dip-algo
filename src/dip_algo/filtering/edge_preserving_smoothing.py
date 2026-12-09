"""Edge-preserving smoothing filters (port of ``EdgePreservingSmoothing``).

License note: the Kuwahara and bilateral filters are derived from the Fourier image
processing library (M. Emre Celebi; ``filter_kuwahara.c``, ``filter_bilateral.c``),
GPL-2.0-or-later. This module is self-contained (no other dip_algo module imports it;
tests in ``tests/test_edge_preserving_smoothing.py``, goldens in
``tests/golden/edge_preserving_smoothing/``) so that it can be handled separately.

Entry points (driver cases ``EDGE_PRESERVING_AND_INTENSITY_SMOOTHING:<N>``), all on the
gray plane:

* :func:`run_kuwahara_filtering` (``RunKuwaharaFiltering``, case 2): Kuwahara filter
  with window ``4 * k + 1`` and four overlapping sub-windows, integer arithmetic.
* :func:`run_kuwahara_filtering_based_on_various_mask`
  (``RunKuwaharaFilteringBasedOnVariousMask`` + ``RunSubKuwahara``, case 4, driver
  ``method = 0``): Kuwahara filter on a 3x3/5x5/7x7 mask in C ``double``.
* :func:`run_nagao_matsuyama_filtering` (``RunNagaoMatsuyamaFiltering`` +
  ``RunSubNagaoMatsuyama``, case 5): Nagao-Matsuyama filter on a 5x5 mask in ``double``.
* :func:`run_bilateral_filtering` (``RunBilateralFiltering`` +
  ``CalculateRangeWeights`` + ``CalculateSpatialWeights``, case 6): brute-force bilateral
  filter in ``double``.

Conversion: every per-pixel loop is a Numba kernel mirroring the C loop and operation
order (no fastmath). Kernels that divide use ``error_model="numpy"`` (IEEE division
without Numba's zero-divisor check, as in C). The bilateral weight tables use Python
``math.exp`` (the same libm ``exp`` as the original). ``pow(x, 2.0)`` of the original is
written ``x * x`` (GCC folds ``pow(x, 2.0)`` to ``x * x``; both are the correctly rounded square). No OpenCV call
exists in the original, so no cv2 is used.

Output pixels the original never writes keep the zero-initialized destination buffer
(0 here): the border of width ``2 * k`` (Kuwahara), the last ``mask`` rows/columns
(various-mask Kuwahara: positions ``i < H - mask``, ``j < W - mask``; the result is
anchored at the top-left of the mask, i.e. shifted by ``mask // 2`` pixels), the last 5
rows/columns (Nagao-Matsuyama, same anchoring) and the border of width
``ceil(3 * sigma_domain)`` (bilateral).

Original behavior reproduced on purpose (marked "Original quirk" in the code):

* ``RunSubNagaoMatsuyama``: region 1 takes ``mask[0][0..3]``, ``mask[1][0..3]``,
  ``mask[2][0]`` (the ``break`` at ``ct == 9`` only leaves the inner loop of a 4x4 scan),
  region 2 contains ``mask[2][2]`` twice, and the minimum variance is
  ``min(var[7], var[8])`` (the loop ``minVar = min(var[i], var[i+1])`` overwrites
  ``minVar``); the output is the mean of the first region whose variance equals it.
* ``RunKuwaharaFiltering``: the variance terms ``count * sum_sq - sum * sum`` are C
  ``int`` and wrap around for large ``KUWAHARA_K_VAL`` (possible from ``k = 10``, a
  21x21 sub-window); the wrapped 32-bit values are compared as in the original (``int``
  overflow is undefined behavior in C; the reference build uses ``-fwrapv``, and MSVC
  wraps as well). Only the default ``k = 1`` is verified against the original binary.

Invalid parameters for which the original divides by zero, reads uninitialized memory or
converts NaN to an integer raise ``ValueError`` (see each function).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

_INT_MAX = 2**31 - 1


@dataclass
class EdgePreservingSmoothingConfig:
    """Parameters of ``EdgePreservingSmoothingConfig.h`` and tunable local constants.

    Attributes:
        KUWAHARA_K_VAL: Kuwahara parameter ``k`` (header comment: must be positive; the
            window size is ``w = 4 * k + 1``). Each of the four sub-windows is
            ``(2k + 1) x (2k + 1)`` (from code). Must be >= 0.
        BILATERAL_SIGMA_RANGE: Range (gray difference) sigma of the bilateral filter
            (from code; header comment: parameter of RunBilateralFiltering). Must be > 0.
        BILATERAL_SIGMA_DOMAIN: Spatial sigma of the bilateral filter (header comment:
            strongly affects the run time). Must be > 0.
        BILATERAL_SIGMA_RULE: Multiplier of both bilateral sigmas giving the half window
            sizes ``ceil(BILATERAL_SIGMA_RULE * sigma)`` (function-local constant, from
            code: "3-sigma rule"). The spatial half window is the filter radius; gray
            differences above the range half window get the weight of the half window.
            Must be > 0.
    """

    KUWAHARA_K_VAL: int = 1
    BILATERAL_SIGMA_RANGE: float = 30.0
    BILATERAL_SIGMA_DOMAIN: float = 3.0
    BILATERAL_SIGMA_RULE: float = 3.0


# ------------------------------------------------------------------ Kuwahara (k)
@njit(cache=True)
def _wrap32(v):
    """C ``int`` result of an exact integer value (two's complement wrap, ``-fwrapv``)."""
    return ((v + 2147483648) & 0xFFFFFFFF) - 2147483648


@njit(cache=True, error_model="numpy")
def _k_kuwahara(src, half_win):
    h, w = src.shape
    count = (half_win + 1) * (half_win + 1)
    dst = np.zeros((h, w), np.uint8)
    s = np.zeros(4, np.int64)
    sq = np.zeros(4, np.int64)
    var = np.zeros(4, np.int64)
    for ir in range(half_win, h - half_win):
        for ic in range(half_win, w - half_win):
            for q in range(4):
                s[q] = 0
                sq[q] = 0
            for iwr in range(ir - half_win, ir + 1):          # sub-windows 0 and 1
                for iwc in range(ic - half_win, ic + 1):
                    g = np.int64(src[iwr, iwc])
                    s[0] += g
                    sq[0] += g * g
                for iwc in range(ic, ic + half_win + 1):
                    g = np.int64(src[iwr, iwc])
                    s[1] += g
                    sq[1] += g * g
            for iwr in range(ir, ir + half_win + 1):          # sub-windows 2 and 3
                for iwc in range(ic - half_win, ic + 1):
                    g = np.int64(src[iwr, iwc])
                    s[2] += g
                    sq[2] += g * g
                for iwc in range(ic, ic + half_win + 1):
                    g = np.int64(src[iwr, iwc])
                    s[3] += g
                    sq[3] += g * g
            for q in range(4):
                # Original quirk: int arithmetic wraps for large windows.
                var[q] = _wrap32(count * sq[q] - s[q] * s[q])
            min_var = var[0]
            out = s[0]
            for q in range(1, 4):
                if var[q] < min_var:
                    min_var = var[q]
                    out = s[q]
            dst[ir, ic] = np.uint8((out // count) & 0xFF)   # sums >= 0: // == C division
    return dst


def run_kuwahara_filtering(image: np.ndarray, config: EdgePreservingSmoothingConfig | None = None) -> np.ndarray:
    """Kuwahara filter (``RunKuwaharaFiltering``, Kuwahara et al. 1976).

    For every pixel at least ``2k`` from the border (``k = KUWAHARA_K_VAL``), the four
    ``(2k + 1) x (2k + 1)`` sub-windows sharing the pixel as a corner are compared by
    ``n * sum(g^2) - sum(g)^2`` (C ``int``); the output is the integer mean of the first
    sub-window (order top-left, top-right, bottom-left, bottom-right) with the smallest
    value. Other pixels are 0.

    Args:
        image: uint8 gray image (H, W).
        config: ``KUWAHARA_K_VAL``.

    Returns:
        uint8 (H, W) filtered image.

    Raises:
        ValueError: ``KUWAHARA_K_VAL < 0`` (the original divides by zero or reads
            outside the image), or a window so large that the sub-window sum overflows
            ``int``.
    """
    cfg = config or EdgePreservingSmoothingConfig()
    src = as_gray(image)
    k = int(cfg.KUWAHARA_K_VAL)
    if k < 0:
        raise ValueError(f"KUWAHARA_K_VAL must be >= 0, got {k}")
    half_win = (4 * k + 1) // 2
    if (half_win + 1) ** 2 * 255 > _INT_MAX:
        raise ValueError(f"KUWAHARA_K_VAL = {k} overflows the int sums of the original")
    return _k_kuwahara(src, half_win)


# ------------------------------------------------------------------ Kuwahara (mask)
@njit(cache=True, error_model="numpy")
def _region_stats(src, y0, x0, rh, rw):
    """Mean and variance (C ``double``, original summation order) of a region."""
    n = float(rh * rw)
    avg = 0.0
    for i in range(rh):
        for j in range(rw):
            avg += float(src[y0 + i, x0 + j])
    avg /= n
    var = 0.0
    for i in range(rh):
        for j in range(rw):
            d = avg - float(src[y0 + i, x0 + j])
            var += d * d                                 # pow(d, 2.0)
    var /= n
    return avg, var


@njit(cache=True)
def _k_kuwahara_mask(src, m):
    h, w = src.shape
    r = (m + 1) // 2
    off = r - 1
    dst = np.zeros((h, w), np.uint8)
    avg = np.empty(4)
    var = np.empty(4)
    for i in range(h - m):
        for j in range(w - m):
            # RunSubKuwahara: regions 1..4 = top-left, bottom-left, top-right, bottom-right.
            avg[0], var[0] = _region_stats(src, i, j, r, r)
            avg[1], var[1] = _region_stats(src, i + off, j, r, r)
            avg[2], var[2] = _region_stats(src, i, j + off, r, r)
            avg[3], var[3] = _region_stats(src, i + off, j + off, r, r)
            # __GET_MIN(v0, __GET_MIN(v1, __GET_MIN(v2, v3))), then the first equal region.
            mv = var[2] if var[2] < var[3] else var[3]
            mv = var[1] if var[1] < mv else mv
            mv = var[0] if var[0] < mv else mv
            idx = 0
            for q in range(4):
                if mv == var[q]:
                    idx = q
                    break
            # SAT_UCHAR((v + 0.5)) with v in [0, 255]: truncation of v + 0.5.
            dst[i, j] = np.uint8(int(avg[idx] + 0.5))
    return dst


def run_kuwahara_filtering_based_on_various_mask(image: np.ndarray, method: Literal[0, 1, 2] = 0) -> np.ndarray:
    """Kuwahara filter on a square mask (``RunKuwaharaFilteringBasedOnVariousMask``).

    The mask of size ``M = 3, 5, 7`` (``method`` 0, 1, 2) is split into four overlapping
    ``(M + 1) / 2`` square regions (top-left, bottom-left, top-right, bottom-right); the
    output is the mean (C ``double``) of the first region with the minimum variance,
    rounded by ``+ 0.5`` and truncation. The mask's top-left corner is the output pixel:
    positions ``i < H - M``, ``j < W - M`` are written, the rest is 0.

    Args:
        image: uint8 gray image (H, W).
        method: 0 (3x3, the driver value), 1 (5x5) or 2 (7x7).

    Returns:
        uint8 (H, W) filtered image.

    Raises:
        ValueError: ``method`` not in 0, 1, 2 (the original uses a 0x0 mask and an
            uninitialized region index).
    """
    src = as_gray(image)
    if method not in (0, 1, 2):
        raise ValueError(f"method must be 0, 1 or 2, got {method}")
    return _k_kuwahara_mask(src, 3 + 2 * int(method))


# ------------------------------------------------------------------ Nagao-Matsuyama
# RunSubNagaoMatsuyama regions as (row, col) lists in the original fill order.
def _nagao_regions():
    regions = []
    # Original quirk: the break at ct == 9 only leaves the inner loop of a 4x4 scan.
    r1 = []
    for i in range(4):
        for j in range(4):
            if len(r1) == 9:
                break
            r1.append((i, j))
    regions.append(r1)
    regions.append([(i, j) for i in range(3) for j in range(1, 3)] + [(2, 2)])   # mask[2][2] twice
    regions.append([(i, j) for i in range(1, 4) for j in range(3, 5)] + [(2, 2)])
    regions.append([(i, j) for i in range(3, 5) for j in range(1, 4)] + [(2, 2)])
    regions.append([(i, j) for i in range(1, 4) for j in range(0, 2)] + [(2, 2)])
    regions.append([(i, j) for i in range(3) for j in range(3) if (i, j) not in ((0, 2), (2, 0))])
    regions.append([(i, j) for i in range(3) for j in range(2, 5) if (i, j) not in ((0, 2), (2, 4))])
    regions.append([(i, j) for i in range(2, 5) for j in range(2, 5) if (i, j) not in ((2, 4), (4, 2))])
    regions.append([(i, j) for i in range(2, 5) for j in range(3) if (i, j) not in ((2, 0), (4, 2))])
    return regions


_NAGAO = _nagao_regions()
# Flat mask indices (row * 5 + col) of region q in its first _NAGAO_N[q] entries.
_NAGAO_IDX = np.zeros((9, 9), np.int64)
_NAGAO_N = np.array([len(r) for r in _NAGAO], np.int64)
for _q, _r in enumerate(_NAGAO):
    for _e, (_y, _x) in enumerate(_r):
        _NAGAO_IDX[_q, _e] = 5 * _y + _x


@njit(cache=True, error_model="numpy")
def _k_nagao(src, idx, cnt):
    h, w = src.shape
    dst = np.zeros((h, w), np.uint8)
    mask = np.empty(25)                          # unsigned char mask[5][5] (as double)
    avg = np.empty(9)
    var = np.empty(9)
    for i in range(h - 5):
        for j in range(w - 5):
            for m in range(5):
                for n in range(5):
                    mask[5 * m + n] = float(src[i + m, j + n])
            for q in range(9):
                a = 0.0
                for e in range(cnt[q]):
                    a += mask[idx[q, e]]
                avg[q] = a / (9.0 if q == 0 else 7.0)
            for q in range(9):
                v = 0.0
                for e in range(cnt[q]):
                    d = avg[q] - mask[idx[q, e]]
                    v += d * d                           # pow(d, 2.0)
                var[q] = v / (9.0 if q == 0 else 7.0)
            # Original quirk: minVar = min(var[7], var[8]) (the loop overwrites minVar),
            # then min(minVar, var[8]); output = mean of the first region with that variance.
            mv = var[7] if var[7] < var[8] else var[8]
            mv = mv if mv < var[8] else var[8]
            k = 0
            for q in range(9):
                if mv == var[q]:
                    k = q
                    break
            dst[i, j] = np.uint8(int(avg[k] + 0.5))      # SAT_UCHAR((v + 0.5))
    return dst


def run_nagao_matsuyama_filtering(image: np.ndarray) -> np.ndarray:
    """Nagao-Matsuyama filter on a 5x5 mask (``RunNagaoMatsuyamaFiltering``).

    Nine regions of the 5x5 mask (a 9-pixel region and eight 7-pixel regions, built as in
    the original, see the module docstring) get a mean and variance in C ``double``; the
    output is the mean of the selected region rounded by ``+ 0.5`` and truncation. The
    mask's top-left corner is the output pixel: positions ``i < H - 5``, ``j < W - 5`` are
    written, the rest is 0.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) filtered image.
    """
    src = as_gray(image)
    return _k_nagao(src, _NAGAO_IDX, _NAGAO_N)


# ------------------------------------------------------------------ bilateral
def _range_weights(win_size: int, sigma: float) -> np.ndarray:
    """``CalculateRangeWeights``: ``exp(k * k * term)``, ``term = -1 / (2 sigma^2)``."""
    half = win_size // 2
    term = -1.0 / (2.0 * sigma * sigma)
    return np.array([math.exp(k * k * term) for k in range(-half, half + 1)], np.float64)


def _spatial_weights(win_size: int, sigma: float) -> np.ndarray:
    """``CalculateSpatialWeights``: ``exp((r^2 + c^2) * term)``, ``term = -1 / (2 sigma^2)``."""
    half = win_size // 2
    term = -1.0 / (2.0 * sigma * sigma)
    return np.array([[math.exp((r * r + c * c) * term) for c in range(-half, half + 1)]
                     for r in range(-half, half + 1)], np.float64)


@njit(cache=True, error_model="numpy")
def _k_bilateral(src, range_w, spat_w, r_half, s_half):
    h, w = src.shape
    win = 2 * s_half + 1
    dst = np.zeros((h, w), np.uint8)
    for ir in range(s_half, h - s_half):
        wr = ir - s_half
        for ic in range(s_half, w - s_half):
            wc = ic - s_half
            center = np.int64(src[ir, ic])
            conv_sum = 0.0
            weight_sum = 0.0
            for i in range(win):
                for j in range(win):
                    g = np.int64(src[wr + i, wc + j])
                    diff = abs(g - center)
                    if diff > r_half:
                        diff = r_half
                    c_weight = spat_w[i, j] * range_w[r_half + diff]
                    conv_sum += c_weight * g
                    weight_sum += c_weight
            # double -> unsigned char (convex combination of [0, 255]: truncation).
            dst[ir, ic] = np.uint8(int(conv_sum / weight_sum))
    return dst


def run_bilateral_filtering(image: np.ndarray, config: EdgePreservingSmoothingConfig | None = None) -> np.ndarray:
    """Brute-force bilateral filter (``RunBilateralFiltering``, Tomasi & Manduchi 1998).

    Weights ``exp(-d^2 / (2 sigma_d^2)) * exp(-g^2 / (2 sigma_r^2))`` over the
    ``(2 s + 1)^2`` window, ``s = ceil(BILATERAL_SIGMA_RULE * BILATERAL_SIGMA_DOMAIN)``;
    gray differences are clamped to ``ceil(BILATERAL_SIGMA_RULE * BILATERAL_SIGMA_RANGE)``.
    Sums in C ``double`` in the original order; the result is truncated. Pixels closer
    than ``s`` to the border are 0.

    Args:
        image: uint8 gray image (H, W).
        config: ``BILATERAL_SIGMA_RANGE``, ``BILATERAL_SIGMA_DOMAIN``,
            ``BILATERAL_SIGMA_RULE``.

    Returns:
        uint8 (H, W) filtered image.

    Raises:
        ValueError: A sigma or ``BILATERAL_SIGMA_RULE`` that is not a positive finite
            number, or a half window above ``INT_MAX / 2`` (the original computes
            ``exp(0 * -inf)`` = NaN weights or overflows ``int``).
    """
    cfg = config or EdgePreservingSmoothingConfig()
    src = as_gray(image)
    range_sigma = float(cfg.BILATERAL_SIGMA_RANGE)
    spatial_sigma = float(cfg.BILATERAL_SIGMA_DOMAIN)
    rule = float(cfg.BILATERAL_SIGMA_RULE)
    halves = []
    for name, v in (("BILATERAL_SIGMA_RANGE", range_sigma), ("BILATERAL_SIGMA_DOMAIN", spatial_sigma)):
        if not (math.isfinite(v) and v > 0 and math.isfinite(rule) and rule > 0):
            raise ValueError(f"{name} and BILATERAL_SIGMA_RULE must be positive, got {v}, {rule}")
        half = math.ceil(rule * v)
        if half > _INT_MAX // 2 - 1:
            raise ValueError(f"half window of {name} = {v} overflows int")
        halves.append(half)
    r_half, s_half = halves
    range_w = _range_weights(2 * r_half + 1, range_sigma)
    if 2 * s_half + 1 > min(src.shape, default=0) or src.size == 0:
        return np.zeros(src.shape, np.uint8)   # no pixel is filtered
    spat_w = _spatial_weights(2 * s_half + 1, spatial_sigma)
    return _k_bilateral(src, range_w, spat_w, r_half, s_half)

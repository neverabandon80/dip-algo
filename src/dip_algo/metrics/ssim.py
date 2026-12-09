"""SSIM and multi-scale SSIM (port of ``ImageQualityAssessment``, cases 8 and 9).

License note: derived from IQA 1.1.2 (Tom Distler, http://tdistler.com/iqa/), BSD 3-Clause.

Self-contained module: no other dip_algo module imports it.

Entry points: :func:`assess_quality_using_ssim` (driver case ``IMAGE_QUALITY_ASSESSMENT:8``) and
:func:`assess_quality_using_multi_scale_ssim` (case 9).

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package; pass the already reduced images.

Conversion: Numba loops in the original's precision (float32 images, float32 products added to a
double sum in kernel order, no fastmath). The convolution adds one kernel element for a whole row
of pixels at a time; every pixel still sums its elements in the original order.

Original behavior reproduced on purpose:

* SSIM of an image smaller than the window in either direction is the empty sum divided by the
  (possibly negative) number of window positions: 0, or NaN when that number is 0.
* Multi-scale SSIM returns infinity when the image is too small (with the default five scales
  and 11x11 window: smaller than 176 pixels in either direction).
* The structure term (``CalculateStructure``) receives the two variances where its parameters
  are standard deviations. It only tests them for zero, so this does not change the result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32


def _mirror(quarter):
    """Full odd-sized symmetric kernel from its upper left quarter (center included)."""
    q = np.array(quarter, F32)
    q = np.concatenate([q, q[:, -2::-1]], axis=1)
    return np.concatenate([q, q[-2::-1]], axis=0)


# 11x11 Gaussian window (sigma 1.5), rounded to 6 decimals as in the original.
_GAUSSIAN = _mirror([
    [0.000001, 0.000008, 0.000037, 0.000112, 0.000219, 0.000274],
    [0.000008, 0.000058, 0.000274, 0.000831, 0.001619, 0.002021],
    [0.000037, 0.000274, 0.001296, 0.003937, 0.007668, 0.009577],
    [0.000112, 0.000831, 0.003937, 0.011960, 0.023294, 0.029091],
    [0.000219, 0.001619, 0.007668, 0.023294, 0.045371, 0.056662],
    [0.000274, 0.002021, 0.009577, 0.029091, 0.056662, 0.070762],
])
# 8x8 uniform window.
_SQUARE = np.full((8, 8), 1.0 / 64.0, F32)
# Low-pass filter for down-sampling (9/7 biorthogonal wavelet filter).
_LPF = _mirror([
    [0.000714, -0.000450, -0.002090, 0.007132, 0.016114],
    [-0.000450, 0.000283, 0.001316, -0.004490, -0.010146],
    [-0.002090, 0.001316, 0.006115, -0.020867, -0.047149],
    [0.007132, -0.004490, -0.020867, 0.071207, 0.160885],
    [0.016114, -0.010146, -0.047149, 0.160885, 0.363505],
])


@dataclass
class SsimConfig:
    """Parameters set in ``AssessQualityUsingSSIM``. Only the defaults are verified.

    Attributes:
        ALPHA: Luminance exponent (code comment).
        BETA: Contrast exponent (code comment).
        GAMMA: Structure exponent (code comment).
        L: Dynamic range, 2^8 - 1 (code comment).
        K1: Stabilization constant 1 (code comment).
        K2: Stabilization constant 2 (code comment).
        F: Down-sampling factor; 0 chooses ``max(1, round(min(W, H) / 256))``, 1 = no
            down-sampling (code comment; other values from code).
        GAUSSIAN: 1 = 11x11 Gaussian window, 0 = 8x8 square window (code comment).
    """

    ALPHA: float = 0.5
    BETA: float = 1.34
    GAMMA: float = 0.5
    L: int = 255
    K1: float = 0.01
    K2: float = 0.03
    F: int = 0
    GAUSSIAN: Literal[0, 1] = 1


@dataclass
class MultiScaleSsimConfig:
    """Parameters set in ``AssessQualityUsingMultiScaleSSIM``. Only the defaults are verified.

    Attributes:
        WANG: 1 = original algorithm by Wang et al., 0 = MS-SSIM* by Rouse/Hemami (header
            comment).
        GAUSSIAN: 1 = 11x11 Gaussian window, 0 = 8x8 square window (header comment).
        SCALES: Number of scaled images (header comment).
        ALPHAS: Luminance exponent of each scale, ``SCALES`` values (header comment).
        BETAS: Contrast exponent of each scale, ``SCALES`` values (header comment).
        GAMMAS: Structure exponent of each scale, ``SCALES`` values (header comment).
    """

    WANG: Literal[0, 1] = 0
    GAUSSIAN: Literal[0, 1] = 1
    SCALES: int = 5
    ALPHAS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.1333)
    BETAS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    GAMMAS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


@njit(cache=True)
def _decimate(img, factor, kernel):
    """``Decimate``: every ``factor``-th filtered pixel, mirrored borders."""
    h, w = img.shape
    kh, kw = kernel.shape
    vc, uc = kh // 2, kw // 2
    sh, sw = h // factor + (h & 1), w // factor + (w & 1)
    out = np.empty((sh, sw), np.float32)
    for y in range(sh):
        for x in range(sw):
            s = 0.0
            for v in range(kh):
                yy = y * factor + v - vc
                if yy < 0:
                    yy = -1 - yy
                elif yy >= h:
                    yy = 2 * h - yy - 1
                for u in range(kw):
                    xx = x * factor + u - uc
                    if xx < 0:
                        xx = -1 - xx
                    elif xx >= w:
                        xx = 2 * w - xx - 1
                    s += np.float64(img[yy, xx] * kernel[v, u])
            out[y, x] = F32(s)
    return out


@njit(cache=True)
def _convolve(img, kernel):
    """``RunConvolution``: positions where the (normalized) kernel lies inside the image."""
    kh, kw = kernel.shape
    h, w = img.shape[0] - kh + 1, img.shape[1] - kw + 1
    out = np.empty((h, w), np.float32)
    acc = np.empty(w, np.float64)
    for y in range(h):
        acc[:] = 0.0
        for v in range(kh):
            row = img[y + v]
            for u in range(kw):
                k = kernel[v, u]
                for x in range(w):
                    acc[x] += np.float64(row[x + u] * k)
        for x in range(w):
            out[y, x] = F32(acc[x])
    return out


@njit(cache=True, inline="always")
def _power(value, exponent):
    if exponent == 1.0:
        return value
    p = math.pow(abs(value), exponent)
    return -p if value < 0.0 else p


@njit(cache=True, error_model="numpy")
def _ssim_sums(ref, cmp, window, alpha, beta, gamma, c1, c2, c3):
    """``GetSSIMValues`` up to the reduction: the sums over all window positions of
    luminance * contrast * structure, luminance, contrast and structure."""
    mu1 = _convolve(ref, window)
    mu2 = _convolve(cmp, window)
    s11 = _convolve(ref * ref, window)
    s22 = _convolve(cmp * cmp, window)
    s12 = _convolve(ref * cmp, window)
    total = sl = sc = ss = 0.0
    for y in range(mu1.shape[0]):
        for x in range(mu1.shape[1]):
            m1 = mu1[y, x]
            m2 = mu2[y, x]
            v1 = s11[y, x] - m1 * m1
            v2 = s22[y, x] - m2 * m2
            cov = s12[y, x] - m1 * m2
            if v1 < 0:
                v1 = F32(0.0)
            if v2 < 0:
                v2 = F32(0.0)
            root = np.float64(F32(math.sqrt(v1 * v2)))
            if c1 == 0 and m1 * m1 == 0 and m2 * m2 == 0:
                lum = 1.0
            else:
                lum = _power((2.0 * m1 * m2 + c1) / np.float64(m1 * m1 + m2 * m2 + c1), alpha)
            if c2 == 0 and v1 + v2 == 0:
                con = 1.0
            else:
                con = _power((2.0 * root + c2) / np.float64(v1 + v2 + c2), beta)
            if c3 == 0 and root == 0 and v1 == 0 and v2 == 0:
                stru = 1.0
            elif c3 == 0 and root == 0 and (v1 == 0 or v2 == 0):
                stru = 0.0
            else:
                stru = _power(np.float64(cov + c3) / (root + c3), gamma)
            total += lum * con * stru
            sl += lum
            sc += con
            ss += stru
    return total, sl, sc, ss


def _constants(k1, k2, dynamic_range):
    a = F32(k1) * F32(dynamic_range)
    b = F32(k2) * F32(dynamic_range)
    return a * a, b * b, b * b / F32(2.0)


def _exponent(x):
    return float(F32(x))


def _pair(image1, image2):
    a, b = as_gray(image1, "image1"), as_gray(image2, "image2")
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"image1 and image2 must have the same non-empty shape, got {a.shape} and {b.shape}")
    return a.astype(F32), b.astype(F32)


def assess_quality_using_ssim(image1: np.ndarray, image2: np.ndarray, config: SsimConfig | None = None) -> np.float32:
    """Structural similarity (``AssessQualityUsingSSIM``, case 8).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).
        config: SSIM parameters.

    Returns:
        Mean SSIM (1 for identical images).
    """
    cfg = config or SsimConfig()
    ref, cmp = _pair(image1, image2)
    h, w = ref.shape
    if not 0 <= cfg.F <= min(w, h):
        raise ValueError("F must be 0..min(W, H)")
    scale = cfg.F or max(1, int(min(w, h) / 256.0 + 0.5))
    if scale > 1:
        low_pass = np.full((scale, scale), F32(1.0) / F32(scale * scale), F32)
        ref, cmp = _decimate(ref, scale, low_pass), _decimate(cmp, scale, low_pass)
        h, w = ref.shape
    window = _GAUSSIAN if cfg.GAUSSIAN else _SQUARE
    h, w = h - window.shape[0] + 1, w - window.shape[1] + 1
    total = 0.0
    if h > 0 and w > 0:
        total = _ssim_sums(ref, cmp, window, _exponent(cfg.ALPHA), _exponent(cfg.BETA), _exponent(cfg.GAMMA),
                           *_constants(cfg.K1, cfg.K2, cfg.L))[0]
    return F32(total / (h * w)) if h * w else F32(np.nan)


def assess_quality_using_multi_scale_ssim(image1: np.ndarray, image2: np.ndarray,
                                          config: MultiScaleSsimConfig | None = None) -> np.float32:
    """Multi-scale structural similarity (``AssessQualityUsingMultiScaleSSIM``, case 9).

    Args:
        image1: uint8 gray image (H, W).
        image2: uint8 gray image (H, W).
        config: MS-SSIM parameters.

    Returns:
        MS-SSIM (1 for identical images); infinity if the image is too small.
    """
    cfg = config or MultiScaleSsimConfig()
    if cfg.SCALES < 1 or not len(cfg.ALPHAS) == len(cfg.BETAS) == len(cfg.GAMMAS) == cfg.SCALES:
        raise ValueError("ALPHAS, BETAS and GAMMAS must have SCALES values")
    ref, cmp = _pair(image1, image2)
    h, w = ref.shape
    smallest = 11 if cfg.GAUSSIAN else 9
    if min(h, w) >> (cfg.SCALES - 1) < smallest:
        return F32(np.inf)
    window = _GAUSSIAN if cfg.GAUSSIAN else _SQUARE
    c = _constants(0.01, 0.03, 255) if cfg.WANG else _constants(0.0, 0.0, 255)
    result = F32(1.0)
    for i in range(cfg.SCALES):
        if i:
            ref, cmp = _decimate(ref, 2, _LPF), _decimate(cmp, 2, _LPF)
        _, lum, con, stru = _ssim_sums(ref, cmp, window, 1.0, 1.0, 1.0, *c)
        size = (ref.shape[0] - window.shape[0] + 1) * (ref.shape[1] - window.shape[1] + 1)
        lum = math.pow(lum / size, _exponent(cfg.ALPHAS[i]))
        con = math.pow(con / size, _exponent(cfg.BETAS[i]))
        stru = math.pow(abs(stru / size), _exponent(cfg.GAMMAS[i]))
        result = result * F32(lum * con * stru)
    return result
